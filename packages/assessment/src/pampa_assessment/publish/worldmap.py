"""The maps of the dataset cards, in the look of every PAMPA map (``pampa_common.worldmap``).

Three maps, each framed around what it shows: the units per H3 cell of the sampling (resolution 5, about
250 km²), the places (OpenStreetMap polygons) of the sample, and the KNN split into neighbour and test
regions (resolution 2). ``split_panels`` puts the splits of several pools side by side in one figure.
The geometry is in ``geometry``; this module only draws, so it is not
mutation-tested. Matplotlib is imported only when drawing, so the GPU workers never need it.
"""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING

import h3

from pampa_assessment.prepare.pool import H3_RESOLUTION
from pampa_assessment.publish.geometry import outline, polygon_rings

# The KNN split in two greens of the map ramp: the regions the neighbours learn from, and the held-out test.
NEIGHBOURS, TEST = "#b7db9c", "#2f4a1b"
SPLIT_LEGEND = ("Neighbour regions", "Held-out test regions")
PANEL_SIZE = (12.0, 3.2)  # inches: two maps of the world's shape side by side, the legend under them

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import polars as pl
    from matplotlib.figure import Figure
    from pampa_common.worldmap import Shapes
    from shapely.geometry.base import BaseGeometry

    from pampa_assessment.identifiers import Cell
    from pampa_assessment.publish.geometry import Ring


def draw(rows: pl.DataFrame, target: Path, unit: str = "sentence") -> Path:
    """Draw the map of the units (sentences or photos) per sampling cell, as PNG."""
    import numpy as np
    from pampa_common import worldmap

    counts = rows.group_by("cell").len().sort("cell")
    cells = np.array([h3.str_to_int(cell) for cell in counts["cell"]], np.uint64)
    label = (
        f"{unit.capitalize()}s per H3 cell (resolution {H3_RESOLUTION}), {rows.height:,} {unit}s. "
        f"Light grey: land with no {unit}."
    )
    rings = [outline(cell) for cell in counts["cell"]]
    return worldmap.counts_map(cells, counts["len"].to_numpy(), target, label, extent=_area(rings))


def draw_polygons(geometries: Sequence[BaseGeometry], target: Path) -> Path:
    """Draw the map of the places (OpenStreetMap polygons) of the sample, as PNG."""
    from pampa_common.worldmap import Shapes

    layer = Shapes(polygon_rings(geometries), "OpenStreetMap places")
    return _shapes([layer], target, f"The {len(geometries):,} places of the sample.")


def draw_split(train: Sequence[Cell], test: Sequence[Cell], target: Path) -> Path:
    """Draw the map of the neighbour and test regions of the KNN split, as PNG."""
    return _shapes(
        _split_layers(train, test), target, "Neighbour and test regions of the KNN split (H3 resolution 2)."
    )


def split_panels(splits: Sequence[tuple[str, pl.DataFrame]]) -> Figure:
    """Draw several KNN splits side by side, one titled map each, with one legend under them all.

    Each split is a title and its regions (``parent``, ``test``), as ``knn/regions.parquet`` holds them.
    Each map is framed around its regions, and its title says how many of them are held out.
    """
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from pampa_common import worldmap

    figure = Figure(figsize=PANEL_SIZE, dpi=worldmap.DPI, facecolor=worldmap.SURFACE)
    grid = {"wspace": 0.04, "left": 0.0, "right": 1.0, "top": 0.86, "bottom": 0.12}
    panels = figure.subplots(1, len(splits), squeeze=False, gridspec_kw=grid)[0]
    for axes, (title, regions) in zip(panels, splits, strict=True):
        test = regions.filter("test")["parent"].to_list()
        layers = _split_layers(regions.filter(~regions["test"])["parent"].to_list(), test)
        worldmap.paint(axes, _area(list(chain.from_iterable(layer.rings for layer in layers))))
        for layer in layers:
            worldmap.draw_shapes(axes, layer)
        heading = f"{title}\n{len(test):,} of {regions.height:,} regions held out"
        axes.set_title(heading, loc="left", color=worldmap.TEXT_SECONDARY, fontsize=worldmap.FONT_SIZE)
    handles = [
        Patch(color=colour, label=name) for name, colour in zip(SPLIT_LEGEND, (NEIGHBOURS, TEST), strict=True)
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=worldmap.FONT_SIZE,
        labelcolor=worldmap.TEXT_SECONDARY,
    )
    return figure


def _split_layers(train: Sequence[Cell], test: Sequence[Cell]) -> list[Shapes]:
    from pampa_common.worldmap import Shapes

    return [
        Shapes([outline(cell) for cell in train], SPLIT_LEGEND[0], NEIGHBOURS),
        Shapes([outline(cell) for cell in test], SPLIT_LEGEND[1], TEST),
    ]


def _shapes(layers: Sequence[Shapes], target: Path, text: str) -> Path:
    from pampa_common import worldmap

    extent = _area(list(chain.from_iterable(layer.rings for layer in layers)))
    return worldmap.shapes_map(layers, target, text, extent=extent)


def _area(rings: Sequence[Ring]) -> tuple[float, float, float, float]:
    """The region around the rings, as ``pampa_common.worldmap.area`` frames it."""
    from pampa_common.worldmap import area

    lons, lats = zip(*chain.from_iterable(rings), strict=True)
    return area(lons, lats)
