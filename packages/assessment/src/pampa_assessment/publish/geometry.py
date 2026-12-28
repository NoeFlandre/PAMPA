"""The geometry of the maps: H3 cell outlines and polygon rings, as (lon, lat) points.

Drawing is in ``worldmap``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import h3

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapely.geometry.base import BaseGeometry

    from pampa_assessment.identifiers import Cell

Ring = list[tuple[float, float]]


def outline(cell: Cell) -> Ring:
    """Return the hexagon of an H3 cell as (lon, lat) points."""
    return [(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]


def polygon_rings(geometries: Sequence[BaseGeometry]) -> list[Ring]:
    """Return the outer ring of every polygon part, as (lon, lat) points."""
    parts = [
        part
        for geometry in geometries
        for part in getattr(geometry, "geoms", [geometry])
        if part.geom_type == "Polygon"
    ]
    return [list(part.exterior.coords) for part in parts]
