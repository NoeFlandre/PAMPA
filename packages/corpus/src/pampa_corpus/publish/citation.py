"""The release's ``CITATION.cff``: how to cite the dataset, at the version its card describes.

The text is built by ``pampa_common.citation``, the same for the three datasets, with the corpus's title,
abstract, licences and words. It is written beside the card, at ``PATH``, from the same release.
"""

from pathlib import Path

from pampa_common.citation import dataset_cff
from pampa_common.files import save_text

from pampa_corpus.publish import card, stac

PATH = "CITATION.cff"
SPDX = {  # the Hub's licence ids as SPDX ids; ``other`` (the websites' text) has none
    "odbl": "ODbL-1.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc0-1.0": "CC0-1.0",
    "cc-by-2.0": "CC-BY-2.0",
    "cc-by-4.0": "CC-BY-4.0",
}


def text(ctx: card.Context) -> str:
    """The ``CITATION.cff`` of the release ``ctx`` describes."""
    return dataset_cff(
        repo_id=ctx.repo_id,
        title=card.TITLE,
        abstract=stac.DESCRIPTION,
        version=card.version(),
        licenses=[SPDX[name] for name in card.licenses(ctx) if name in SPDX],
        keywords=card.TAGS,
    )


def write(ctx: card.Context, out: Path) -> Path:
    """Write the release's ``CITATION.cff`` to ``out / PATH``."""
    path = out / PATH
    save_text(path, text(ctx))
    return path
