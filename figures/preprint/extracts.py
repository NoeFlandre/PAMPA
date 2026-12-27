"""The report's map of the Geofabrik extracts, ``pbf_extracts_polygons_map.pdf``, drawn by ``pampa_corpus``.

The map counts every polygon of the 386 extracts, one centroid per OpenStreetMap object. Those counts come
from the PBF files themselves (83 GB), so they are made first on Grid'5000, one job per batch of extracts
(``pampa-corpus geofabrik-count``), and gathered in one small file (``pampa-corpus geofabrik-map``, see
``pampa_corpus.geofabrik``). This script draws that file.

Run:  uv run --project ../../packages/corpus python extracts.py COUNTS_FILE [OUTPUT_DIR]   (default: here)
"""

from __future__ import annotations

import sys
from pathlib import Path

from pampa_common.log import say
from pampa_corpus import geofabrik
from release import record
from style import DEJAVU, style

DRAWN = "pbf_extracts_polygons_map.pdf"


def main(counts: Path, out: Path) -> None:
    """Draw ``counts`` into ``out``, with no line under the colour scale."""
    with style(DEJAVU):
        geofabrik.draw(counts, out / DRAWN, label="")
    record("extracts", (DRAWN,), out)
    say(f"{DRAWN} drawn from {counts}")


if __name__ == "__main__":
    counts, *out = sys.argv[1:]
    main(Path(counts), Path(out[0]) if out else Path(__file__).parent)
