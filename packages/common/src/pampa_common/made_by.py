"""What made a file: the code, the command and the input data. Every Parquet file says it in its footer.

``record`` gives the three facts of the process that asks, as text:

- ``code_commit``: the commit of the code. A job exports it in ``CODE_COMMIT``. Elsewhere Git gives it, or the
  installation when the package comes from GitHub. Code with changes that are not committed ends in
  ``+changes``. ``unknown`` when nothing tells.
- ``command``: the command line. A full path is cut to its last name, so no folder of a machine is
  published.
- ``inputs``: a JSON list of what the process has read so far, each with its version:
  ``owner/dataset@commit``, ``models/owner/model@commit``, or ``https://...#checksum``.

``pampa_common.hub`` and ``pampa_common.pinned`` note what they read, so no step has to. The list is what the
process has read before it writes: it can name more than one table needs, never less. There is no date, so the
same command on the same inputs gives the same record.

``problems`` tells whether a record is good enough for a public dataset. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

CODE, COMMAND, INPUTS = "code_commit", "command", "inputs"
EARLIER = "earlier"  # the records of the files that this one was rewritten from, oldest first
UNKNOWN = "unknown"
CHANGED = "+changes"
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
_GIT_S = 60  # a home on a slow network disk

_read: set[str] = set()


def note(name: str, version: str, *, sep: str = "@") -> None:
    """Remember that this process read ``name`` at ``version``."""
    _read.add(f"{name}{sep}{version}")


def note_record(record: Mapping[str, str]) -> None:
    """Remember the inputs of a file that this process reads, from the ``record`` in its footer."""
    _read.update(json.loads(record.get(INPUTS, "[]")))


def inputs() -> list[str]:
    """What this process has read, in order of name."""
    return sorted(_read)


def forget() -> None:
    """Start again with nothing read: for a process that runs several commands, such as the tests."""
    _read.clear()


def _git(folder: Path, *arguments: str) -> str | None:
    """What a Git command says in ``folder``, or None when it fails or there is no Git."""
    try:
        # A fixed list of words, and the Git of the machine.
        done = subprocess.run(
            ["git", "-C", str(folder), *arguments],
            capture_output=True,
            text=True,
            check=True,
            timeout=_GIT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _checked_out(file: Path) -> str | None:
    """The commit of the Git checkout that tracks ``file``, None when none does.

    A package installed in the environment of another project is inside its folder, but not one of its files.
    """
    if not _git(file.parent, "ls-files", file.name):
        return None
    commit = _git(file.parent, "rev-parse", "HEAD")
    changes = _git(file.parent, "status", "--porcelain", "--untracked-files=no", ":/")
    return commit if commit is None or changes == "" else commit + CHANGED


def _installed(distribution: str) -> str | None:
    """The commit that ``distribution`` was installed from, None when it does not come from Git."""
    try:
        # The library reads it, always as UTF-8.
        # ast-grep-ignore: named-encoding
        origin = json.loads(metadata.distribution(distribution).read_text("direct_url.json") or "{}")
    except metadata.PackageNotFoundError:
        return None
    commit = origin.get("vcs_info", {}).get("commit_id")
    return None if commit is None else str(commit)


@lru_cache(maxsize=1)
def _found() -> str:
    """The commit that the files of this package tell."""
    return _checked_out(Path(__file__).resolve()) or _installed("pampa-common") or UNKNOWN


def commit(environ: Mapping[str, str] = os.environ) -> str:
    """The commit of the code that runs: ``CODE_COMMIT``, else what Git or the installation says."""
    given = environ.get("CODE_COMMIT", "")
    return given if _COMMIT.fullmatch(given) else _found()


def _without_folders(argument: str) -> str:
    """``argument`` with a full path cut to its last name, also after ``--option=``."""
    option, equals, value = argument.rpartition("=")
    return f"{option}{equals}{Path(value).name}" if value.startswith(("/", "~")) else argument


def command(argv: Sequence[str] | None = None) -> str:
    """The command line of this process, without the folders of the machine."""
    program, *arguments = sys.argv if argv is None else argv
    path = Path(program)
    name = f"python -m {path.parent.name}" if path.name == "__main__.py" else path.name
    return " ".join([name, *(shlex.quote(_without_folders(argument)) for argument in arguments)])


def record() -> dict[str, str]:
    """What makes the files that this process writes now."""
    return {CODE: commit(), COMMAND: command(), INPUTS: json.dumps(inputs())}


def after(old: Mapping[str, str]) -> dict[str, str]:
    """The footer of a file rewritten from one whose footer is ``old``: its other facts stay.

    ``old`` may name the code that made the values, such as the job that ran a model. That record is not lost:
    it goes to the end of ``earlier``. A footer that names this same code and no command is not an older
    file: it is a table that this process stamped itself (``pampa_common.layout.provenance``).
    """
    new = record()
    before = {key: old[key] for key in (CODE, COMMAND, INPUTS) if key in old}
    kept = {key: value for key, value in old.items() if key not in before}
    return {**kept, **_history(kept, before, new), **new}


def _history(kept: Mapping[str, str], before: Mapping[str, str], new: Mapping[str, str]) -> dict[str, str]:
    """``earlier`` with the record ``before`` at its end, nothing if that record is not of older code."""
    if not before or before in (new, {CODE: new[CODE]}):
        return {}
    return {EARLIER: json.dumps([*json.loads(kept.get(EARLIER, "[]")), before])}


def problems(footers: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    """Why a file may not go in a public dataset, for each path of ``footers`` whose footer is not enough."""
    found = {path: _problem(footer.get(CODE)) for path, footer in footers.items()}
    return {path: f"{path}: {problem}" for path, problem in found.items() if problem}


def _problem(code: str | None) -> str | None:
    if code is None:
        return "it does not say which code made it. Write it with pampa_common.parquet"
    if code.endswith(CHANGED):
        return f"its code had changes that are not committed ({code}). Commit them, then run it again"
    if not _COMMIT.fullmatch(code):
        return f"the code that made it is {code!r}, not a commit. Set CODE_COMMIT, then run it again"
    return None
