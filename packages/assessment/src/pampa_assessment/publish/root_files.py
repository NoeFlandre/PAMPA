"""The ``CITATION.cff`` and STAC Collection at the dataset's root, as every PAMPA dataset has them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common import citation, stac
from pampa_common.files import save_text

from pampa_assessment import settings

if TYPE_CHECKING:
    from pathlib import Path

TITLE = "PAMPA Assessment"
ABSTRACT = (
    "How well a language model or a nearest-neighbour vote recovers the EUNIS habitat or the ESA WorldCover "
    "land cover of a place from the PAMPA Corpus sentences and photo captions about it: every answer, "
    "score and map."
)
KEYWORDS = ["PAMPA", "evaluation", "EUNIS", "ESA WorldCover", "land cover", "OpenStreetMap"]
# The rows quote corpus texts (ODbL, CC BY-SA) and the EUNIS and WorldCover classes (CC BY).
LICENSES = {
    "ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
}


def citation_text(version: str) -> str:
    """The dataset's ``CITATION.cff`` at Hub tag ``version``."""
    return citation.dataset_cff(
        repo_id=settings.RESULTS_DATASET,
        title=TITLE,
        abstract=ABSTRACT,
        version=version,
        licenses=list(LICENSES),
        keywords=KEYWORDS,
    )


def collection(points: pl.LazyFrame) -> dict[str, object]:
    """The STAC Collection of the evaluated places ``points`` (``lat``, ``lon``).

    The texts and photos carry their own dates in their datasets, so the interval is open at both ends.
    """
    lon, lat = pl.col("lon"), pl.col("lat")
    box = points.select(west=lon.min(), south=lat.min(), east=lon.max(), north=lat.max()).collect().row(0)
    return stac.collection(
        repo_id=settings.RESULTS_DATASET,
        title=TITLE,
        description=ABSTRACT,
        bbox=list(box),
        interval=[None, None],
        keywords=KEYWORDS,
        licenses=LICENSES,
    )


def write(folder: Path, points: pl.LazyFrame, version: str) -> list[Path]:
    """Write both files into ``folder``, the dataset's root."""
    cff = folder / "CITATION.cff"
    save_text(cff, citation_text(version))
    return [cff, stac.write(folder, collection(points))]
