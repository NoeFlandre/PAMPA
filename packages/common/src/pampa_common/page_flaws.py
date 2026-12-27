"""Known security flaws in the libraries that a web page loads by link.

``uv audit`` reads the lock files, and these libraries are in none: the page names them by address, and
``inputs.csv`` lists each address as a ``script`` (``pampa_common.inputs`` checks that the list is complete).
This check asks OSV, the public list that ``uv audit`` uses too, about the version in each address.

``python -m pampa_common.page_flaws ROOT`` exits 1 when a library has a known flaw. An address that does not
name a package and its version fails too, since nothing could be said about it. A library that is bundled
inside another one is not seen: the address names only the outer one.
"""

import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from pampa_common import inputs, pinned, retry

OSV = "https://api.osv.dev/v1/query"
# https://unpkg.com/<package>@<version>/<file>, where the package can have a scope: @scope/name.
_LIBRARY = re.compile(r"https://unpkg\.com/(?P<name>(?:@[^/@]+/)?[^/@]+)@(?P<version>\d+\.\d+\.\d+[^/]*)/")


def _library(address: str) -> tuple[str, str]:
    """The npm package and the version that ``address`` names; raise ValueError when it names none."""
    found = _LIBRARY.match(address)
    if not found:
        raise ValueError(f"{address}: not https://unpkg.com/<package>@<exact version>/<file>")
    return str(found["name"]), str(found["version"])


def _known(name: str, version: str) -> list[dict[str, Any]]:
    """The flaws that OSV lists for this version of an npm package."""
    question = {"package": {"name": name, "ecosystem": "npm"}, "version": version}
    request = Request(OSV, json.dumps(question).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=pinned.TIMEOUT_S) as answer:  # noqa: S310
        return json.load(answer).get("vulns", [])


def _fixes(flaw: dict[str, Any]) -> list[str]:
    """The versions that fix ``flaw``, one per line of releases."""
    return [
        event["fixed"]
        for affected in flaw["affected"]
        for lines in affected.get("ranges", [])
        for event in lines["events"]
        if "fixed" in event
    ]


def _loaded(root: Path) -> dict[tuple[str, str], set[str]]:
    """The code that loads each library, by its package and version."""
    readers: dict[tuple[str, str], set[str]] = {}
    for row in inputs.read(root):
        if row.kind == "script":
            readers.setdefault(_library(row.name), set()).update(row.used_by.split())
    return readers


def _described(flaw: dict[str, Any]) -> str:
    """The address of ``flaw``, what it does and what fixes it."""
    fixed = ", ".join(_fixes(flaw)) or "no version yet"
    return f"https://osv.dev/{flaw['id']} ({flaw.get('summary', 'no summary')}). Fixed in: {fixed}"


def flaws(root: Path) -> Iterator[str]:
    """One line per known flaw in the libraries that the pages of the repository ``root`` load."""
    for (name, version), readers in _loaded(root).items():
        for flaw in retry.retry(lambda name=name, version=version: _known(name, version)):
            yield f"{name} {version}, loaded by {' '.join(sorted(readers))}: {_described(flaw)}"


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.page_flaws ROOT``."""
    problems = list(flaws(Path(argv[0])))
    print("\n".join(problems or ["No known flaw in the libraries that the pages load"]))  # noqa: T201
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
