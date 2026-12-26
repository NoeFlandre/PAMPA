"""The report's k chart: level-1 F1 of each eval's best pool against the number of neighbours k.

Draws the chart of the Assessment card (``by_k_chart``, one row of four panels) from the scores of
PAMPA-Assessment at REVISION, and writes it as figure.pdf (vector, Inter embedded as Type 3, since Inter is a
CFF font) and figure.png (200 dpi), both on white. Reads only the small score files, never the predictions.

Run:  uv run --project ../../packages/assessment python build.py [OUTPUT_DIR]   (default: this folder)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
from huggingface_hub import snapshot_download
from pampa_assessment.comparison.figures import WHITE, by_k_chart
from pampa_assessment.root_card import ROOT_POOLS, SMALL_FILES, hub_variant

REPO = "NoeFlandre/PAMPA-Assessment"
# Hub PR #16: nearest neighbours trained on the 100k sample only.
REVISION = "7694a1d0a2b2e218404f905914b83ee2c50491b8"
PNG_DPI = 200


def main(out: Path) -> None:
    """Download the score files once, draw the chart and write figure.pdf and figure.png into ``out``."""
    mpl.rcParams.update({"font.family": "Inter", "pdf.fonttype": 3})
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(
            snapshot_download(
                REPO, repo_type="dataset", revision=REVISION, allow_patterns=SMALL_FILES, local_dir=tmp
            )
        )
        pools = [hub_variant(snap / name, name) for name in ROOT_POOLS if (snap / name).is_dir()]
        figure = by_k_chart(pools)
    figure.savefig(out / "figure.pdf", format="pdf", facecolor=WHITE, bbox_inches="tight")
    figure.savefig(out / "figure.png", format="png", dpi=PNG_DPI, facecolor=WHITE, bbox_inches="tight")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
