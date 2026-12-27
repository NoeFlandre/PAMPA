"""The country and continent of a point, from its coordinates and one pinned set of borders.

The Corpus and the photos get them the same way: the borders are Natural Earth's 1:10m Admin 0 countries,
version 5.1.2 (`URL`, pinned by `SHA256`). A point takes the country whose polygon holds it, else the nearest
one within `MAX_DEGREES` (about 11 km at the equator: points on the shore or just off it, which the 1:10m
generalization of the coastline leaves outside). A point farther out, or without coordinates, has none.
`country` is the polygon's ``ADMIN`` name and `continent` its ``CONTINENT``. Needs the ``places`` extra.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import shapely

from pampa_common import pinned

if TYPE_CHECKING:
    from collections.abc import Sequence

URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson"
SHA256 = "239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255"
MAX_DEGREES = 0.1
FULL_TURN = 360  # degrees of longitude
COUNTRY, CONTINENT = "ADMIN", "CONTINENT"
# Every value of `CONTINENT` in the borders.
CONTINENTS = (
    "Africa",
    "Antarctica",
    "Asia",
    "Europe",
    "North America",
    "Oceania",
    "Seven seas (open ocean)",
    "South America",
)


@dataclass(frozen=True)
class Borders:
    """Country polygons in a search tree, with each one's country and continent."""

    tree: shapely.STRtree
    country: np.ndarray
    continent: np.ndarray


def borders_from(features: Sequence[dict[str, Any]]) -> Borders:
    """The borders of GeoJSON features with ``ADMIN`` and ``CONTINENT`` properties."""
    geometries = [shapely.geometry.shape(feature["geometry"]) for feature in features]
    names = np.array([feature["properties"][COUNTRY] for feature in features], dtype=object)
    continents = np.array([feature["properties"][CONTINENT] for feature in features], dtype=object)
    return Borders(shapely.STRtree(geometries), names, continents)


@cache
def natural_earth() -> Borders:
    """The pinned Natural Earth borders, downloaded once into the machine's temporary folder."""
    path = pinned.fetch(URL, SHA256, Path(tempfile.gettempdir()) / "pampa-natural-earth")
    return borders_from(json.loads(path.read_text(encoding="utf-8"))["features"])


def _nearest(borders: Borders, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points within `MAX_DEGREES` of a polygon, and the nearest one of each.

    A point close to ±180° with none on its side is tried a full turn away, on the other side.
    """
    near, nearest = borders.tree.query_nearest(
        shapely.points(lon, lat), max_distance=MAX_DEGREES, all_matches=False
    )
    edge = np.setdiff1d(np.flatnonzero(np.abs(lon) > FULL_TURN / 2 - MAX_DEGREES), near)
    across = shapely.points(lon[edge] - np.copysign(FULL_TURN, lon[edge]), lat[edge])
    found, other = borders.tree.query_nearest(across, max_distance=MAX_DEGREES, all_matches=False)
    return np.concatenate([near, edge[found]]), np.concatenate([nearest, other])


def locate(lat: np.ndarray, lon: np.ndarray, borders: Borders) -> tuple[np.ndarray, np.ndarray]:
    """The country and continent of each point (None where there is none), as two object arrays."""
    country = np.full(len(lat), None, dtype=object)
    continent = np.full(len(lat), None, dtype=object)
    known = np.flatnonzero(~(np.isnan(lat) | np.isnan(lon)))
    points = shapely.points(lon[known], lat[known])
    inside, polygon = _holding(points, borders.tree)
    first = np.unique(inside, return_index=True)[1]  # a point on a shared border takes the first polygon
    inside, polygon = inside[first], polygon[first]
    outside = np.setdiff1d(np.arange(len(known)), inside)
    near, nearest = _nearest(borders, lon[known[outside]], lat[known[outside]])
    rows = np.concatenate([known[inside], known[outside[near]]])
    found = np.concatenate([polygon, nearest])
    country[rows], continent[rows] = borders.country[found], borders.continent[found]
    return country, continent


def _holding(points: np.ndarray, tree: shapely.STRtree) -> tuple[np.ndarray, np.ndarray]:
    """Each point inside a polygon of ``tree``, and that polygon, as positions sorted by point.

    The tree finds the polygons whose box holds the point. Each polygon is prepared once to test its points:
    the tree's own ``intersects`` prepares the points instead, about 50 times slower on borders this detailed.
    """
    shapely.prepare(tree.geometries)
    point, polygon = tree.query(points)
    held = shapely.intersects(tree.geometries[polygon], points[point])
    return point[held], polygon[held]


def place(frame: pl.DataFrame, borders: Borders | None = None) -> pl.DataFrame:
    """`frame` with `country` and `continent` from its `lat` and `lon` (added if missing, kept in place)."""
    lat = frame["lat"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    lon = frame["lon"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    country, continent = locate(lat, lon, borders or natural_earth())
    return frame.with_columns(
        pl.Series("country", country.tolist(), dtype=pl.String),
        pl.Series("continent", continent.tolist(), dtype=pl.String),
    )
