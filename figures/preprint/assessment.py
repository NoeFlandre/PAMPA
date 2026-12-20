"""The report's Assessment charts, drawn by ``pampa_assessment`` from PAMPA-Assessment at REVISION.

Writes, into this folder (or OUTPUT_DIR):

- ``evals_landuse_translation.pdf``: the language model's micro F1 on land-use and on translated sentences
- ``evals_heldout_regions.pdf``: the held-out test regions of the best sentence pool of each task

Both are the card's figures (``assets/results/texts.png`` and ``held_out.png``), as vector PDF with Inter
embedded as Type 3 (Inter is a CFF font). Reads only the small score and split files, never the predictions.

Run:  uv run --project ../../packages/assessment python assessment.py [OUTPUT_DIR]   (default: this folder)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from pampa_assessment import hub
from pampa_assessment.comparison.figures import WHITE, held_out_panels, texts_chart
from pampa_assessment.root_card import ROOT_POOLS, SMALL_FILES, hub_variant
from pampa_assessment.worldmap import split_panels
from pampa_common import worldmap
from style import INTER, style

REPO = "NoeFlandre/PAMPA-Assessment"
REVISION = "f5cac722dc0014963ffac36fd83ab3a6e40f1404"  # tag v2.2, the release the report cites


def main(out: Path) -> None:
    """Download the small files once, then draw both charts into ``out``."""
    with tempfile.TemporaryDirectory() as tmp, style(INTER):
        snap = hub.snapshot(REPO, SMALL_FILES, revision=REVISION, local_dir=Path(tmp))
        pools = [hub_variant(snap / name, name) for name in ROOT_POOLS if (snap / name).is_dir()]
        texts_chart(pools).savefig(
            out / "evals_landuse_translation.pdf", format="pdf", facecolor=WHITE, bbox_inches="tight"
        )
        worldmap.save(split_panels(held_out_panels(pools)), out / "evals_heldout_regions.pdf")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
