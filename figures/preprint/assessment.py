"""The report's Assessment charts, drawn by ``pampa_assessment`` from the PAMPA-Assessment release.

Writes, into this folder (or OUTPUT_DIR):

- ``evals_landuse_translation.pdf``: the language model's micro F1 on land-use and on translated sentences
- ``evals_heldout_regions.pdf``: the held-out test regions of the best sentence pool of each task
- ``evals_knn_llm.pdf``: micro and macro F1 of each eval's best pool against the number of neighbours k

They are the card's figures (``texts.png``, ``held_out.png`` and ``by_k.png`` of ``assets/results/``), as
vector PDF with Inter embedded as Type 3 (Inter is a CFF font). Reads only the small score and split
files, never the predictions.

Run:  uv run --project ../../packages/assessment python assessment.py [OUTPUT_DIR]   (default: this folder)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from pampa_assessment.layout import ROOT_POOLS
from pampa_assessment.publish.comparison.figures import WHITE, by_k_chart, held_out_panels, texts_chart
from pampa_assessment.publish.root_card import SMALL_FILES, hub_variant
from pampa_assessment.publish.worldmap import split_panels
from pampa_common import worldmap
from pampa_common.hub import Hub
from release import RELEASES, record, revision
from style import INTER, style

DRAWN = ("evals_landuse_translation.pdf", "evals_heldout_regions.pdf", "evals_knn_llm.pdf")


def main(out: Path) -> None:
    """Download the small files once, then draw the charts into ``out``."""
    with tempfile.TemporaryDirectory() as tmp, style(INTER):
        snap = Hub().snapshot(
            RELEASES["assessment"]["repo"],
            SMALL_FILES,
            revision=revision("assessment"),
            dest=Path(tmp),
        )
        pools = [hub_variant(snap / name) for name in ROOT_POOLS if (snap / name).is_dir()]
        for chart, name in ((texts_chart, "evals_landuse_translation"), (by_k_chart, "evals_knn_llm")):
            chart(pools).savefig(out / f"{name}.pdf", format="pdf", facecolor=WHITE, bbox_inches="tight")
        worldmap.save(split_panels(held_out_panels(pools)), out / "evals_heldout_regions.pdf")
    record("assessment", DRAWN, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
