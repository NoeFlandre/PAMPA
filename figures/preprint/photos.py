"""The report's Photos figures, drawn by ``pampa_photos`` from the PAMPA-Photos release.

Writes, into this folder (or OUTPUT_DIR):

- ``photos_caption_counts.pdf``: captioned photos per H3 cell, with no line under the colour scale
- ``histogram_captioner_agreement.pdf``: cosine of each photo's two caption embeddings, against random pairs
- ``mosaic_wikimedia.jpg``: the card's Wikimedia landscape score mosaic, saved again as a lighter JPEG

Downloads about 36 GB once (``captions/``, ``index/``, ``caption_embeddings/``, the mosaic) into a temporary
folder. With the cosines, it takes about 10 minutes on 4 cores.

Run:  uv run --project ../../packages/photos python photos.py [OUTPUT_DIR]   (default: this folder)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import polars as pl
from pampa_photos import hub, layout
from pampa_photos.caption import caption_similarity
from pampa_photos.caption.caption_similarity import KEYS
from pampa_photos.publish import caption_agreement, caption_counts
from PIL import Image
from release import record, revision
from style import DEJAVU, INTER, style

REVISION = hub.Revision(revision("photos"))
# The mosaic is not committed, so it is not recorded.
DRAWN = ("photos_caption_counts.pdf", "histogram_captioner_agreement.pdf")
MOSAIC = layout.LANDSCAPE_MOSAIC.format(source="wikimedia")
MOSAIC_QUALITY = 85  # the card's mosaic is 1.1 MB, this one 0.9 MB, lighter for the report's compiler


def counts(work: Path, out: Path) -> None:
    """The map of captioned photos per cell."""
    local = hub.download_folders([caption_counts.FOLDER, "index"], work / "counts", REVISION)
    keys = caption_counts.captioned(local / caption_counts.FOLDER)
    points = pl.scan_parquet(local / "index" / "*.parquet").select(*KEYS, "lat", "lon").collect()
    with style(INTER):
        caption_counts.counts_map(
            caption_counts.cell_counts(keys, points), out / "photos_caption_counts.pdf", label=""
        )


def agreement(work: Path, out: Path) -> None:
    """The histogram of the caption cosines."""
    scores = caption_agreement.measure(caption_similarity.download(work, REVISION))
    with style(DEJAVU):
        caption_agreement.histogram(scores, out / "histogram_captioner_agreement.pdf")


def mosaic(work: Path, out: Path) -> None:
    """The Wikimedia mosaic of the card, as a progressive JPEG."""
    image = Image.open(hub.download_file(hub.REPO, MOSAIC, work, revision=REVISION))
    image.convert("RGB").save(
        out / "mosaic_wikimedia.jpg", "JPEG", quality=MOSAIC_QUALITY, optimize=True, progressive=True
    )


def main(out: Path) -> None:
    """Download what each figure reads, once, and draw it into ``out``."""
    with tempfile.TemporaryDirectory() as tmp:
        for figure in (counts, agreement, mosaic):
            figure(Path(tmp), out)
    record("photos", DRAWN, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
