"""The STAC Collection each PAMPA dataset keeps at ``stac/collection.json``, for Earth-observation tools.

A STAC Collection is metadata only: a catalogue or a client such as pystac-client finds the dataset by area
and date through it, then reads the rows from the Hub as the card shows. Plain JSON, so the jobs' images gain
no dependency.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pampa_common.files import save_text

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime
    from pathlib import Path

PATH = "stac/collection.json"
VERSION = "1.1.0"


def collection(
    *,
    repo_id: str,
    title: str,
    description: str,
    bbox: Sequence[float],
    interval: Sequence[datetime | None],
    keywords: Sequence[str],
    licenses: Mapping[str, str],
) -> dict[str, object]:
    """The Collection of the Hub dataset ``repo_id``, whose rows lie in ``bbox`` and ``interval``.

    An open end of ``interval`` is ``None``.

    ``licenses`` maps each SPDX id to its text; with more than one, the Collection's license is ``other``.
    """
    page = f"https://huggingface.co/datasets/{repo_id}"
    own = f"{page}/resolve/main/{PATH}"
    links = [
        {"rel": "root", "href": own, "type": "application/json", "title": title},
        {"rel": "self", "href": own, "type": "application/json"},
        {"rel": "describedby", "href": page, "type": "text/html", "title": "Dataset card"},
        *(
            {"rel": "license", "href": url, "type": "text/html", "title": name}
            for name, url in licenses.items()
        ),
    ]
    times = [None if moment is None else moment.strftime("%Y-%m-%dT%H:%M:%SZ") for moment in interval]
    return {
        "type": "Collection",
        "id": repo_id.replace("/", "-"),
        "stac_version": VERSION,
        "description": description,
        "links": links,
        "title": title,
        "extent": {"spatial": {"bbox": [list(bbox)]}, "temporal": {"interval": [times]}},
        "license": next(iter(licenses)) if len(licenses) == 1 else "other",
        "keywords": list(keywords),
    }


def write(folder: Path, document: Mapping[str, object]) -> Path:
    """Write ``document`` to ``folder / PATH``, as the Hub serves it."""
    path = folder / PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    save_text(path, json.dumps(document, indent=2) + "\n")
    return path
