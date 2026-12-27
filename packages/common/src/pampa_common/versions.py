"""Check that the lock files of the repository give each library in one version.

Each package, Space and job environment has its own ``uv.lock``, so a library can drift: the shared code then
passes its tests with one version and runs with another. The check compares the libraries that a
``pyproject.toml`` asks for by name. Those that only come with another library may differ.

A list holds the exceptions, one per line: the library, the folder, the version, and the reason. ``*`` stands
for every folder, or every version. The check fails once an exception is no longer needed::

    huggingface-hub  packages/corpus  1.33.0  SGLang refuses the version 2
    torch            *                *       each GPU job keeps its own version

Usage, at the root of the repository: ``git ls-files '*uv.lock' | python -m pampa_common.versions LIST``.
Standard library only.
"""

from __future__ import annotations

import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

_NAME = re.compile(r"[\w.-]+")
ANY = "*"


class Locked(NamedTuple):
    """One version of a library in the lock of one folder."""

    library: str
    folder: str
    version: str


def _name(requirement: str) -> str:
    """The library that ``requirement`` asks for, as the locks write it."""
    return re.sub(r"[_.]", "-", _NAME.findall(requirement)[0]).lower()


def _asked(folder: Path) -> set[str]:
    """The libraries that the project in ``folder`` asks for by name, its extras and its groups included."""
    settings = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
    project = settings["project"]
    lists = [
        project.get("dependencies", []),
        *project.get("optional-dependencies", {}).values(),
        *settings.get("dependency-groups", {}).values(),
    ]
    return {_name(item) for items in lists for item in items if isinstance(item, str)}


def _locked(folder: Path) -> set[Locked]:
    """What the lock of ``folder`` holds. The packages of this repository come from no registry."""
    packages = tomllib.loads((folder / "uv.lock").read_text(encoding="utf-8"))["package"]
    return {
        Locked(package["name"], folder.as_posix(), package["version"].partition("+")[0])
        for package in packages
        if "registry" in package["source"]
    }


def _exceptions(path: Path) -> list[Locked]:
    """The exceptions listed in ``path``. Each needs a reason."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            library, folder, version, *reason = line.split(maxsplit=3)
            if not reason:
                raise ValueError(f"{path}: {line}: give the reason")
            rows.append(Locked(library, folder, version))
    return rows


def _covers(exception: Locked, locked: Locked) -> bool:
    return all(mine in {ANY, its} for mine, its in zip(exception, locked, strict=True))


def _is_needed(exception: Locked, all_locked: set[Locked]) -> bool:
    """Whether the library would have several versions without ``exception``, and it covers one of them."""
    versions = {locked.version for locked in all_locked if locked.library == exception.library}
    return len(versions) > 1 and any(_covers(exception, locked) for locked in all_locked)


def _where(library: str, found: set[Locked]) -> str:
    """The versions of ``library`` and the folders that have each, or nothing when there is only one."""
    folders = defaultdict(list)
    for locked in sorted(found):
        if locked.library == library:
            folders[locked.version].append(locked.folder)
    if len(folders) < 2:  # noqa: PLR2004 (one version, or none)
        return ""
    return ", ".join(f"{version} in {' '.join(names)}" for version, names in sorted(folders.items()))


def _drifted(asked: set[str], found: set[Locked], path: Path) -> list[str]:
    """The libraries ``asked`` for that have several versions in ``found``."""
    places = {library: _where(library, found) for library in sorted(asked)}
    return [
        f"{library}: {where}. Choose one and run `uv lock --upgrade-package {library}==VERSION` in the other "
        f"folders, or list the exception and its reason in {path}"
        for library, where in places.items()
        if where
    ]


def _outdated(exceptions: list[Locked], all_locked: set[Locked], path: Path) -> list[str]:
    """The exceptions that no version needs."""
    return [
        f"{' '.join(row)}: {path} lists it, and it is no longer needed"
        for row in exceptions
        if not _is_needed(row, all_locked)
    ]


def disagreements(folders: list[Path], path: Path) -> list[str]:
    """The libraries that ``folders`` lock in several versions, and the exceptions of ``path`` not needed."""
    asked = set().union(*map(_asked, folders))
    all_locked = set().union(*map(_locked, folders))
    exceptions = _exceptions(path)
    excused = {locked for locked in all_locked for row in exceptions if _covers(row, locked)}
    return _drifted(asked, all_locked - excused, path) + _outdated(exceptions, all_locked, path)


def main(argv: list[str]) -> int:
    """Entry point: the paths of the lock files on standard input, the list of exceptions in ``argv``."""
    folders = [Path(line).parent for line in sys.stdin.read().split()]
    problems = disagreements(folders, Path(argv[0]))
    print("\n".join(problems or [f"{len(folders)} lock files give each library in one version"]))  # noqa: T201
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
