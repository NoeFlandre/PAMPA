"""PCA maps of the caption embeddings, one per platform, as in the PAMPA Corpus.

Each caption's embedding is averaged per H3 cell (maps.CELL_RESOLUTION). One PCA per platform gives three
axes, weighted by each cell's captions (up to maps.FULL_COUNT), so thin cells count less; each cell is
coloured by its scores on the axes (red, green, blue), each axis stretched between its 2nd and 98th
percentile, and cells with fewer than maps.FULL_COUNT captions are drawn fainter. The photo maps use the
same rule.

Writes the map on the Hub at ``layout.CAPTION_PCA``: assets/maps/caption_pca/<model>/<source>.png.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos caption-pca --source mapillary
      [--model lfm3_vl]
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pampa_common import worldmap
from pampa_common.log import say

from pampa_photos import hub, layout, maps
from pampa_photos.caption_embed import DIM
from pampa_photos.config import work_root

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_photos.hub import HubApi, HubFs

LOW, HIGH = 2, 98
AXES = 3
MODEL_NAMES = {layout.GEMMA: "Gemma 4 E4B", layout.LFM: "LFM3-VL-2B"}


def caption_map(
    cells: np.ndarray, colours: np.ndarray, path: Path, label: str, model: str = layout.GEMMA
) -> Path:
    """The places coloured by their RGB, on the Equal Earth map."""
    return worldmap.rgb_map(
        cells,
        colours,
        path,
        f"Mean embedding of the {MODEL_NAMES[model]} captions of each H3 cell (resolution "
        f"{maps.CELL_RESOLUTION}) of {label}, projected on the 3 first principal components of the cells, "
        f"weighted by their captions (up to {maps.FULL_COUNT}), as red, green and blue. Cells with "
        f"fewer than {maps.FULL_COUNT} captions are drawn fainter. Places with similar colours have similar "
        "captions; a colour has no fixed meaning.",
    )


def run(
    api: HubApi, fs: HubFs, source: str, work: Path, model: str = layout.GEMMA
) -> Path:  # pragma: no cover
    """Map, variance and axis ends of one platform, written to the Hub. Returns the local map file."""
    photos = maps.platform_photos(api, fs, source)
    cells, means = maps.cell_means(api, fs, photos, f"caption_embeddings/{model}/{source}/", DIM)
    counts = photos.group_by("h3_cell").len().sort("h3_cell")["len"].to_numpy().astype(float)
    weights = maps.cell_weights(counts)
    mean, axes = maps.principal_axes(means, AXES, weights)
    rgb = maps.rgb_from_scores((means - mean) @ axes, LOW, HIGH)
    png = caption_map(
        cells, np.column_stack([rgb, maps.cell_alpha(counts)]), work / f"{model}_{source}.png", source, model
    )
    hub.commit(
        api,
        [(png, layout.CAPTION_PCA.format(model=model, source=source))],
        [],
        f"Caption PCA of {source}, {MODEL_NAMES[model]} captions",
    )
    return png


def main(*, source: str, model: str = layout.GEMMA) -> None:  # pragma: no cover
    """Draw the caption PCA map of one source, and commit it."""
    api, fs = hub.connect()
    png = run(api, fs, source, work_root(), model)
    say(f"{source}: {png}")
