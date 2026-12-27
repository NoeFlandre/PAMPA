"""The releases the charts are drawn from (``../releases.csv``) and their record (``drawn.json``).

``drawn.json`` names, for each PDF of this folder, the dataset and the revision it was drawn from and its
SHA-256. The tests compare it with the files and with ``../releases.csv``, so a chart left behind by a new
release, or replaced by hand, fails them.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

with (Path(__file__).parents[1] / "releases.csv").open(encoding="utf-8") as file:
    RELEASES = {row["dataset"]: row for row in csv.DictReader(file)}
RECORD = "drawn.json"


def revision(dataset: str) -> str:
    """The commit of the release of ``dataset`` that the figures read."""
    return RELEASES[dataset]["revision"]


def record(dataset: str, names: tuple[str, ...], out: Path) -> None:
    """Note in ``out`` that the figures ``names``, just drawn there, come from the release of ``dataset``."""
    path = out / RECORD
    drawn = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for name in names:
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        drawn[name] = {"dataset": dataset, "revision": revision(dataset), "sha256": digest}
    path.write_text(json.dumps(drawn, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def outdated(folder: Path) -> list[str]:
    """What is wrong with the PDFs of ``folder``: not recorded, changed since, or older than their release."""
    drawn = json.loads((folder / RECORD).read_text(encoding="utf-8"))
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.glob("*.pdf")}
    found = [f"{name}: in {RECORD} but not in the folder" for name in sorted(drawn.keys() - files.keys())]
    for name, digest in sorted(files.items()):
        if name not in drawn or drawn[name]["sha256"] != digest:
            found.append(f"{name}: not the file its script drew")
        elif drawn[name]["revision"] != revision(drawn[name]["dataset"]):
            found.append(f"{name}: drawn from an older release of {drawn[name]['dataset']}")
    return found
