"""Check that ``releases.csv`` names the newest release of each dataset.

The figures read the releases of ``releases.csv``. When a dataset has a newer one, they are out of date:
the check names it and fails. It makes two requests per dataset and downloads nothing.

Run:  uv run --project ../packages/corpus python releases.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from pampa_common.hub import Hub

RELEASES = Path(__file__).parent / "releases.csv"


def version(tag: str) -> tuple[int, ...]:
    """``v4.1.3`` as (4, 1, 3), so that v4.10 comes after v4.9."""
    return tuple(int(part) for part in tag.removeprefix("v").split("."))


def problem(release: dict[str, str], tags: list[str], commit: str) -> str | None:
    """What is wrong with ``release``, given the ``tags`` of its repo and the ``commit`` its tag is on."""
    newest = max(tags, key=version)
    if newest != release["tag"]:
        return f"{release['repo']}: the figures read {release['tag']}, the newest release is {newest}"
    if commit != release["revision"]:
        return f"{release['repo']}: {newest} is {commit}, not {release['revision']}"
    return None


def check(release: dict[str, str]) -> str | None:
    """``problem`` of ``release`` as the Hub is now."""
    door = Hub()
    commit = door.revision(release["repo"], release["tag"])
    return problem(release, door.releases(release["repo"]), commit)


def main() -> int:
    """Check every release, print what is wrong and return the exit code."""
    with RELEASES.open(encoding="utf-8") as file:
        releases = list(csv.DictReader(file))
    found = [line for release in releases if (line := check(release))]
    sys.stdout.write("\n".join(found or ["the figures read the newest releases"]) + "\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
