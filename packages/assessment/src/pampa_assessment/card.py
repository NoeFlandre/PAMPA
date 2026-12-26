"""What the cards of the results dataset share: their header, the names of the pools, tables and folds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pampa_assessment import settings
from pampa_assessment.photos import CAPTIONERS

if TYPE_CHECKING:
    import polars as pl

# The predictions quote corpus texts, which keep their licenses: ODbL (OpenStreetMap), CC BY-SA 4.0
# (Wikipedia, Wikivoyage) and other (websites, photos); the truth comes from the EUNIS habitat maps and
# ESA WorldCover, both CC BY 4.0. The MIT code license does not apply.
META = """---
license:
- odbl
- cc-by-sa-4.0
- cc-by-4.0
- other
pretty_name: PAMPA Assessment
size_categories:
- 1M<n<10M
task_categories:
- text-classification
language:
- eng
tags:
- eunis
- habitat
- land-cover
- worldcover
- openstreetmap
- geospatial
"""

# Where a run's English comes from: the suffix of the pool's name.
SENTENCES = {
    "original": "",
    "translated": ", translated",
    "matched": ", English in the translated cells",
}


# The evals, in card order: (task, unit, heading).
EVALS = (
    ("eunis", "sentence", "EUNIS habitats, corpus sentences"),
    ("eunis", "photo", "EUNIS habitats, photo captions"),
    ("worldcover", "sentence", "WorldCover land cover, corpus sentences"),
    ("worldcover", "photo", "WorldCover land cover, photo captions"),
)
# What a sentence pool's land-use decision means, in the pool's name.
MEANING = {"yes": "describes land use", "no": "does not"}


def pool_name(
    unit: str,
    landuse: str,
    *,
    labelling_round: str = settings.DEFAULT_ROUND,
    captioner: str = "",
    sentences: str = "original",
) -> str:
    """Return a pool's name: its captioner, or its labeller, decision and text."""
    if unit == "photo":
        return f"{CAPTIONERS[captioner][0]} captions"
    labeller = settings.LABELLER_NAMES[labelling_round]
    return f"{labeller}, {MEANING[landuse]}{SENTENCES[sentences]}"


def card_title(
    task: str,
    unit: str,
    landuse: str,
    *,
    labelling_round: str = settings.DEFAULT_ROUND,
    captioner: str = "",
    sentences: str = "original",
) -> str:
    """Return a folder card's title, as the root card names the pool."""
    name = pool_name(
        unit,
        landuse,
        labelling_round=labelling_round,
        captioner=captioner,
        sentences=sentences,
    )
    return f"{next(h for t, u, h in EVALS if t == task and u == unit)}: {name}"


@dataclass(frozen=True)
class KnnResults:
    """What the KNN job wrote and the cards read: scores per k and level, and the regions."""

    metrics: pl.DataFrame
    regions: pl.DataFrame


LEGEND_RECORD = settings.LEGEND_URL.split("/files/")[0]
WORLDCOVER_RECORD = "https://esa-worldcover.org/en/data-access"


def exhibit(intro: str, body: str, caption: str) -> str:
    """Return a table with its legend, as ``pampa_common.skeleton`` checks it: ``intro``, then a caption."""
    return f"{intro}\n\n{body}\n\n*Table: {caption}*"


def folded(summary: str, body: str) -> str:
    """Return ``body`` folded under a ``summary`` line the reader clicks to open."""
    return f"<details>\n<summary>{summary}</summary>\n\n{body.strip()}\n\n</details>\n"


def front_matter(configs: str = "") -> str:
    """Return the YAML header of a card, with the dataset configs of the root card.

    The Hub reads configs only from the root README, so folder cards list none.
    """
    listed = f"configs:\n{configs}" if configs else ""
    return f"{META}{listed}---\n"
