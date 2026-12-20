"""Numbers behind the maps: points counted in their H3 cells.

Every map and every count of the Corpus is at one resolution, ``CELL_RESOLUTION``: points are counted in
their H3 cell, and the maps (``pampa_common.worldmap``) draw those cells on the Equal Earth projection,
which keeps areas true. The PCA
maps use the same cells: each text counts once, in its cell, and each cell shows the mean of its texts.
"""

import h3
import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
from pampa_common.world import MAP_RESOLUTION

CELL_RESOLUTION = MAP_RESOLUTION  # the one resolution of every count and map: cells of about 250 km²


def cell_area_km2(resolution: int = CELL_RESOLUTION) -> str:
    """The mean area of a cell, to the nearest ten km² (``250`` at resolution 5)."""
    return f"{round(h3.average_hexagon_area(resolution, unit='km^2'), -1):,.0f}"


def h3_cells(lon: np.ndarray, lat: np.ndarray, resolution: int = CELL_RESOLUTION) -> np.ndarray:
    """Each point's H3 cell, as 64-bit ids."""
    pairs = zip(np.asarray(lat, float), np.asarray(lon, float), strict=True)
    return np.fromiter((h3_int.latlng_to_cell(a, o, resolution) for a, o in pairs), np.uint64, len(lat))


def hex_counts(points: pl.DataFrame) -> pl.DataFrame:
    """Sum ``n`` per H3 ``cell`` (64-bit id, at ``CELL_RESOLUTION``) of each (lat, lon) point, in cell order.

    A map draws its cells in this order, and neighbours overlap at their edges: a fixed order draws the same
    map on every run.
    """
    cells = h3_cells(points["lon"].to_numpy(), points["lat"].to_numpy(), CELL_RESOLUTION)
    counts = pl.DataFrame({"cell": cells, "n": points["n"]}, schema={"cell": pl.UInt64, "n": pl.Int64})
    return counts.group_by("cell").agg(pl.col("n").sum()).sort("cell")
