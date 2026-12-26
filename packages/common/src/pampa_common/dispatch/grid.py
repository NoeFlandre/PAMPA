"""Grid'5000 as a launcher sees it: every call goes through the frontend of a site, over ssh or rsync.

A site that does not answer raises `GridError`. That says nothing about its jobs, so the launcher leaves them
as they were. A job that OAR refuses is an answer: `submit` returns None.
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pampa_common.dispatch import oar, oarnodes, storage, worksite

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Callable, Sequence

    from pampa_common.dispatch.oar import Job, Request

    Runner = Callable[[Sequence[str], str], str]

SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-o", "StrictHostKeyChecking=accept-new")
UNREACHABLE = 255  # the exit status of ssh when it could not reach the host
TIMEOUT_S = 300
NOT_CODE = (".git", ".venv", "__pycache__", "*.pyc")


class GridError(Exception):
    """A site did not answer, or answered something unreadable."""


def run(argv: Sequence[str], stdin: str) -> str:
    """Run a command and return its output."""
    return subprocess.run(
        argv, input=stdin, capture_output=True, text=True, check=True, timeout=TIMEOUT_S
    ).stdout


class Grid:
    """The operations of a launcher on the sites. `runner` runs a local command, given its standard input."""

    def __init__(self, runner: Runner = run) -> None:
        self._runner = runner

    def _run(self, argv: Sequence[str], stdin: str = "") -> str:
        try:
            return self._runner(argv, stdin)
        except subprocess.SubprocessError as error:
            detail = getattr(error, "stderr", None) or error
            raise GridError(str(detail).strip()[-300:]) from error

    def on(self, site: str, command: str, stdin: str = "") -> str:
        """Run a shell command on a site's frontend, from the home folder."""
        return self._run([*SSH, f"{site}.grid5000.fr", command], stdin)

    def jobs(self, site: str) -> list[Job]:
        """The user's jobs on a site, whichever tool submitted them."""
        try:
            return oar.parse_jobs(self.on(site, "oarstat -u -J"))
        except ValueError as error:
            raise GridError(f"{site}: unreadable job list") from error

    def free_gpus(self, site: str) -> Counter[str]:
        """Free GPUs per ``cluster|gpu_model`` on a site."""
        return oarnodes.count_free(self.on(site, "oarnodes"))

    def passes(self, site: str, check: str) -> bool:
        """Whether a shell test succeeds on a site's frontend."""
        return "yes" in self.on(site, f"if {check}; then echo yes; fi")

    def usage(self, site: str) -> str:
        """The last line of the site's usage-policy check."""
        return self.on(site, f"usagepolicycheck --sites {site} 2>&1 | tail -1").strip()

    def room_gb(self, site: str) -> float:
        """What the user may still write in a site's home before the quota warns (`storage`)."""
        room = storage.room_gb(self.on(site, "quota -w 2>&1 || true"))  # it fails when a quota is exceeded
        if room is None:
            raise GridError(f"{site}: unreadable storage quota")
        return room

    def submit(self, site: str, request: Request) -> int | None:
        """Submit a job. Its id, or None when OAR refused it."""
        line = f"mkdir -p {shlex.quote(request.logs)} && {shlex.join(request.argv())}"
        try:
            return oar.submitted_id(self._runner([*SSH, f"{site}.grid5000.fr", line], ""))
        except subprocess.CalledProcessError as error:
            if error.returncode == UNREACHABLE:
                raise GridError(f"{site}: no answer to a submission") from error
            return None
        except subprocess.SubprocessError as error:
            raise GridError(f"{site}: {error}") from error

    def cancel(self, site: str, ids: Sequence[int]) -> None:
        """Delete jobs."""
        self.on(site, shlex.join(["oardel", *map(str, ids)]))

    def folder(self, site: str, root: str, command: str, items: Sequence[str] = ()) -> dict[str, Any]:
        """Run a command of `worksite` on the work folder `root` of a site, and return its answer.

        The frontend's Python reads the program from ssh, so a site needs no copy of this package and never
        runs an older one.
        """
        source = Path(worksite.__file__).read_text(encoding="utf-8")
        call = f"\nprint(json.dumps(run({root!r}, {command!r}, {list(items)!r})))\n"
        try:
            return json.loads(self.on(site, "python3 -", source + call))
        except ValueError as error:
            raise GridError(f"{site}: unreadable work folder") from error

    def _rsync(self, *args: str) -> None:
        self._run(["rsync", "-a", "-e", shlex.join(SSH), *args])

    def pull(self, site: str, source: str, dest: Path) -> None:
        """Copy the files of a site's folder that `dest` lacks. Files being written (hidden) stay there."""
        self._rsync("--ignore-existing", "--exclude=.*", f"{site}.grid5000.fr:{source}/", f"{dest}/")

    def push_code(self, site: str, source: Path, dest: str) -> None:
        """Make a site's folder `dest` a copy of the code at `source`, with the files its links point to."""
        excluded = [f"--exclude={name}" for name in NOT_CODE]
        self._rsync("--delete", "--copy-unsafe-links", *excluded, f"{source}/", f"{site}.grid5000.fr:{dest}/")
