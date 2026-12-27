"""The geometry of the world maps: land outlines and cells, the Equal Earth projection, H3 cell outlines.

The land is Natural Earth's 1:110m land (version 5.1.2, public domain), shipped with the package. The
projection is Equal Earth (Šavrič, Patterson and Jenny, 2018), on a unit sphere. Needs the ``maps`` extra
(numpy, h3). The maps' look is in ``worldmap``.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Any

import h3
import h3.api.basic_int as h3_int
import numpy as np

LAND = files("pampa_common").joinpath("assets/ne_110m_land.geojson")
LATITUDES = (-60, 85)  # the maps' latitude range: south of Patagonia to north of Greenland
# The H3 resolutions shared by the datasets: every card map and count is at MAP_RESOLUTION (cells of about
# 250 km²); the explorer Spaces open at EXPLORER_RESOLUTION (about 1,770 km², light to browse) and can show
# each of EXPLORER_RESOLUTIONS.
MAP_RESOLUTION = 5
EXPLORER_RESOLUTION = 4
EXPLORER_RESOLUTIONS = (2, 3, 4, 5, 6)
HALF_TURN = 180  # degrees of longitude: a ring wider than this crosses the antimeridian
_A1, _A2, _A3, _A4 = 1.340264, -0.081106, 0.000893, 0.003796
_M = np.sqrt(3) / 2

Ring = list[tuple[float, float]]


@cache
def land() -> dict[str, Any]:
    """The packaged land outlines, as a GeoJSON feature collection, read once."""
    return json.loads(LAND.read_text(encoding="utf-8"))


@cache
def land_cells(resolution: int = MAP_RESOLUTION) -> np.ndarray:
    """The cells whose centre is on land, south of the maps' range left out, sorted; computed once."""
    cells: set[int] = set()
    for feature in land()["features"]:
        if feature["bbox"][3] >= LATITUDES[0]:
            cells.update(h3.str_to_int(c) for c in h3.geo_to_cells(feature["geometry"], resolution))
    return np.array(sorted(cells), dtype=np.uint64)


def outline(steps: int = 181) -> np.ndarray:
    """The projected edge of the map: the ±180° meridians over ``LATITUDES``, as one closed ring.

    Parallels are straight lines in Equal Earth, so the ring's two closing edges follow them exactly.
    """
    x, y = equal_earth(np.full(steps, 180.0), np.linspace(*LATITUDES, steps))
    return np.concatenate([np.column_stack([x, y]), np.column_stack([-x, y])[::-1]])


def equal_earth(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal Earth coordinates of each (lon, lat) in degrees, on a unit sphere."""
    theta = np.arcsin(_M * np.sin(np.radians(lat)))
    t2 = theta**2
    t6 = t2**3
    x = np.radians(lon) * np.cos(theta) / (_M * (_A1 + 3 * _A2 * t2 + t6 * (7 * _A3 + 9 * _A4 * t2)))
    return x, theta * (_A1 + _A2 * t2 + t6 * (_A3 + _A4 * t2))


def cell_rings(cells: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Each H3 cell's projected outline, and the index of the cell each ring draws.

    A cell across ±180° gets a second ring on the other side of the map (``projected``).
    """
    rings, owners = [], []
    for i, cell in enumerate(cells):
        lat, lon = np.array(h3_int.cell_to_boundary(int(cell))).T
        sides = projected(lon, lat)
        rings += sides
        owners += [i] * len(sides)
    return rings, np.array(owners, dtype=np.int64)


def projected(lon: np.ndarray, lat: np.ndarray) -> list[np.ndarray]:
    """A (lon, lat) ring in Equal Earth, twice if it crosses ±180°: once on each side of the map.

    Such a ring's longitudes jump by a full turn; it is made continuous past 180°, then copied a turn west.
    The map's frame crops what lies outside.
    """
    if np.ptp(lon) <= HALF_TURN:
        return [np.column_stack(equal_earth(lon, lat))]
    lon = np.where(lon < 0, lon + 2 * HALF_TURN, lon)
    return [np.column_stack(equal_earth(lon - 2 * HALF_TURN, lat)), np.column_stack(equal_earth(lon, lat))]
