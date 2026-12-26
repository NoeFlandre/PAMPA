"""The pytest fixtures of the rehearsals: the code a site would clone, and a fake Grid'5000 with its Hub."""

from __future__ import annotations

import random
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cluster import SITES, Cluster
from hub import FakeHub

if TYPE_CHECKING:
    from collections.abc import Generator

    from cluster import Job

REPOSITORY = Path(__file__).resolve().parents[4]
REPOSITORY_URL = "https://github.com/NoeFlandre/PAMPA.git"
IDENTITY = ["-c", "user.name=rehearsal", "-c", "user.email=rehearsal@example.org"]


def git(*args: str, at: Path) -> str:
    """Run git in a folder and return what it prints."""
    done = subprocess.run(["git", *args], cwd=at, capture_output=True, text=True, check=True)  # noqa: S603, S607
    return done.stdout.strip()


@pytest.fixture(scope="session")
def code(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The working tree of this repository as one commit on main: what the sites clone."""
    target = tmp_path_factory.mktemp("code") / "PAMPA"
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "packages", at=REPOSITORY)
    for name in filter(None, listed.split("\0")):
        source = REPOSITORY / name
        if source.exists() or source.is_symlink():
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / name, follow_symlinks=False)
    git("init", "-q", "-b", "main", at=target)
    git("add", "--all", at=target)
    git(*IDENTITY, "commit", "-q", "-m", "The code under test", at=target)
    return target


def never_run(package: Path) -> list[str]:
    """The job scripts of a package that no rehearsal reaches.

    A rehearsal names the script it submits. The rest of a job is what that script, or the package's code and
    configurations, name in turn.
    """
    left = {path.name: path.read_text() for path in (package / "scripts" / "g5k").glob("*.sh")}
    named = [
        path.read_text()
        for pattern in ("tests/rehearsal/*.py", "src/**/*.py", "configs/*.toml")
        for path in package.glob(pattern)
    ]
    while named:
        text = named.pop()
        found = [name for name in left if re.search(rf"\b{re.escape(name)}\b", text)]
        named += [left.pop(name) for name in found]
    return sorted(left)


@dataclass
class Rehearsal:
    """A fake Grid'5000, its Hub, and the code its sites clone."""

    cluster: Cluster
    hub: FakeHub
    code: Path

    def clone(self, folder: str, *sites: str) -> None:
        """Clone the code into `folder` of the homes of `sites` (every site by default)."""
        for site in sites or SITES:
            git("clone", "-q", str(self.code), folder, at=self.cluster.home(site))

    def push_images(self, name: str, *flavours: str) -> None:
        """Publish the image of the code's commit, as CI does, in each flavour (`""`: the package's own)."""
        commit = git("log", "-1", "--format=%H", at=self.code)
        for flavour in flavours or ("",):
            self.cluster.push_image(name, f"{flavour}-{commit}" if flavour else commit)

    def job(self, line: str, **options: str) -> Job:
        """Submit an oarsub line on Nancy and run the job. It and those it submits must succeed."""
        job = self.cluster.run(self.cluster.submit(line, **options))
        for ran in self.cluster.jobs("Terminated"):
            assert ran.id < job.id or ran.status == 0, ran.output()
        return job

    def writes(self, job: Job) -> int:
        """How many times a job wrote to the Hub."""
        counter = self.cluster.root / f"writes-{job.id}"
        return counter.stat().st_size if counter.exists() else 0

    def survives(self, line: str) -> None:
        """Kill the job of `line` after each of its writes to the Hub, submit it again, and compare.

        The second job must leave the Hub as an uninterrupted one does: no file lost, no commit made twice.
        It starts two hours later, when what the dead job had claimed is free again.
        """
        saved = self.cluster.root.parent / "before"
        shutil.copytree(self.hub.root, saved)
        writes = self.writes(self.job(line))
        expected = self.hub.state()
        assert writes, f"{line} writes nothing to the Hub"
        for number in range(1, writes + 1):
            shutil.rmtree(self.hub.root)
            shutil.copytree(saved, self.hub.root)
            killed = self.cluster.run(self.cluster.submit(line), kill_after=number)
            assert killed.status == -signal.SIGKILL, killed.output()
            self.cluster.sleep(2 * 3600)
            again = self.cluster.run(self.cluster.submit(line))
            assert again.status == 0, f"killed after write {number}, then: {again.output()}"
            assert self.hub.state() == expected, f"killed after write {number}"
        shutil.rmtree(saved)


@pytest.fixture
def grid(tmp_path: Path, code: Path) -> Generator[Rehearsal]:
    """An empty fake Grid'5000 and Hub."""
    first_job = random.randrange(10**7, 10**9)  # noqa: S311 (its files in /tmp are named after it)
    cluster = Cluster.create(tmp_path / "grid", first_job)
    for site in SITES:
        config = f'[url "{code}"]\n\tinsteadOf = {REPOSITORY_URL}\n'
        (cluster.home(site) / ".gitconfig").write_text(config)
    yield Rehearsal(cluster, FakeHub.of(cluster), code)
    cluster.close()
