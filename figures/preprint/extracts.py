"""The report's map of the Geofabrik extracts, ``pbf_extracts_polygons_map.pdf``, drawn by ``pampa_corpus``.

The map counts every polygon of the 386 extracts, one centroid per OpenStreetMap object. Those counts come
from the PBF files themselves (83 GB), so they are made first on Grid'5000, one job per batch of extracts
(``pampa-corpus geofabrik-count``, see ``pampa_corpus.geofabrik``). This script draws them.

Run:  uv run --project ../../packages/corpus python extracts.py CELLS_DIR [OUTPUT_DIR]   (default: here)
"""

from __future__ import annotations

import sys
from pathlib import Path

from pampa_common.log import say
from pampa_corpus import geofabrik
from release import record
from style import DEJAVU, style

DRAWN = "pbf_extracts_polygons_map.pdf"


def main(cells: Path, out: Path) -> None:
    """Draw the counts of ``cells`` into ``out``, with no line under the colour scale."""
    with style(DEJAVU):
        polygons = geofabrik.draw(cells, out / DRAWN, label="")
    record("extracts", (DRAWN,), out)
    say(f"{polygons:,} polygons")


if __name__ == "__main__":
    cells, *out = sys.argv[1:]
    main(Path(cells), Path(out[0]) if out else Path(__file__).parent)
