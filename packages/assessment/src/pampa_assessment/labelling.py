"""Ground truth from a land-cover raster: class shares of polygons, codes of points.

Ported from GeoReSeT-Corpus-Eval at commit 0f8d706 (scripts/label_polygons_shares.py,
src/georeset_corpus_eval/raster.py, label_coordinates.py). Polygons are labelled in
the raster's CRS; points are given in WGS84 and projected here. rasterio and shapely
load where used, so the GPU workers never import them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from rasterio.coords import BoundingBox
    from rasterio.io import DatasetReader
    from shapely.geometry import Point
    from shapely.geometry.base import BaseGeometry

NODATA = 65535
WGS84 = "EPSG:4326"


@dataclass(frozen=True)
class Label:
    """The EUNIS label of one polygon or point, or the reason it has none."""

    codes: tuple[int, ...] = ()
    shares: tuple[float, ...] = ()
    method: str | None = None
    reason: str | None = None


def polygon_shares(
    geometry: BaseGeometry,
    src: DatasetReader,
    nodata: int = NODATA,
    max_pixels: int | None = None,
) -> Label:
    """Return each class's share over the pixels whose centres lie in the polygon.

    With ``max_pixels``, a larger window is read at a coarser scale (the raster's
    overviews), so very large polygons stay cheap to read.
    """
    from affine import Affine
    from rasterio.errors import WindowError
    from rasterio.features import geometry_mask, geometry_window

    try:
        window = geometry_window(src, [geometry])
    except WindowError:  # thinner than a pixel's rounding
        return Label(reason="no_pixel_centre")
    height, width = read_shape(int(window.height), int(window.width), max_pixels)
    pixels = src.read(1, window=window, out_shape=(height, width))
    transform = src.window_transform(window) @ Affine.scale(window.width / width, window.height / height)
    mask = geometry_mask([geometry], out_shape=pixels.shape, transform=transform, invert=True)
    return _shares(pixels[mask], nodata)


def read_shape(height: int, width: int, max_pixels: int | None) -> tuple[int, int]:
    """Return the shape to read a window at: as is, or scaled down to ``max_pixels``."""
    if not max_pixels or height * width <= max_pixels:
        return max(1, height), max(1, width)
    scale = (height * width / max_pixels) ** 0.5
    return max(1, round(height / scale)), max(1, round(width / scale))


def _shares(inside: np.ndarray, nodata: int) -> Label:
    if inside.size == 0:
        return Label(reason="no_pixel_centre")
    valid = inside[inside != nodata]
    if valid.size == 0:
        return Label(reason="all_nodata")
    values, counts = np.unique(valid, return_counts=True)
    shares = counts / counts.sum()
    return Label(
        codes=tuple(int(value) for value in values),
        shares=tuple(float(share) for share in shares),
        method="polygon",
    )


def _inside(x: float, y: float, bounds: BoundingBox) -> bool:
    return bool(
        np.isfinite(x)
        and np.isfinite(y)
        and bounds.left <= x < bounds.right
        and bounds.bottom < y <= bounds.top
    )


def _boxes_overlap(box: tuple[float, float, float, float], bounds: BoundingBox) -> bool:
    x0, y0, x1, y1 = box
    return x0 < bounds.right and x1 > bounds.left and y0 < bounds.top and y1 > bounds.bottom


def centroid_label(point: Point, src: DatasetReader, nodata: int = NODATA) -> Label:
    """Return the label of the pixel under a point, or why there is none."""
    if not _inside(point.x, point.y, src.bounds):
        return Label(reason="centroid_outside_raster")
    row, col = src.index(point.x, point.y)
    if row >= src.height or col >= src.width:  # so close to the edge that its pixel rounds past it
        return Label(reason="centroid_outside_raster")
    code = int(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
    if code == nodata:
        return Label(reason="nodata")
    return Label(codes=(code,), shares=(1.0,), method="centroid")


def label_polygon(
    geometry: BaseGeometry,
    src: DatasetReader,
    nodata: int = NODATA,
    max_pixels: int | None = None,
) -> Label:
    """Return the label of one polygon, in the raster's CRS.

    The shares over the pixels whose centres lie inside the polygon; when none does,
    the pixel under its centroid. Polygons outside the raster have no label.
    """
    if not _boxes_overlap(geometry.bounds, src.bounds):
        return Label(reason="bounding_box_no_overlap")
    label = polygon_shares(geometry, src, nodata, max_pixels)
    if label.method is not None or label.reason == "all_nodata":
        return label
    return centroid_label(geometry.centroid, src, nodata)


def label_table(
    polygon_ids: Sequence[str], labels: Sequence[Label], prefix: str, names: Mapping[int, str]
) -> pl.DataFrame:
    """Return one row per polygon, in the layout of the corpus' ``polygons/<prefix>`` folder.

    ``<prefix>_code`` and ``<prefix>_shares`` list the classes and their shares,
    ``max_<prefix>_share_code`` and ``_label`` name the largest one (the lowest code on a tie),
    with ``names`` giving each code's name. ``label_method`` says how the label was read,
    ``unlabelled_reason`` why there is none.
    """
    schema = {
        "overlaps_raster": pl.Boolean,
        f"{prefix}_code": pl.List(pl.UInt16),
        f"{prefix}_shares": pl.List(pl.Float64),
        f"max_{prefix}_share_code": pl.UInt16,
        f"max_{prefix}_share_label": pl.String,
        "label_method": pl.String,
        "unlabelled_reason": pl.String,
    }
    rows = [_row(label, names) for label in labels]
    table = pl.DataFrame(rows, schema=schema, orient="row")
    return table.insert_column(0, pl.Series("polygon_id", list(polygon_ids), dtype=pl.String))


def _row(label: Label, names: Mapping[int, str]) -> tuple[object, ...]:
    """Return one polygon's row of ``label_table``, after ``polygon_id``."""
    code = _dominant(label)
    return (
        label.reason != "bounding_box_no_overlap",
        list(label.codes) or None,
        list(label.shares) or None,
        code,
        None if code is None else names[code],
        label.method,
        label.reason,
    )


def _dominant(label: Label) -> int | None:
    """Return the class with the largest share, the lowest code on a tie; None without a label."""
    if not label.codes:
        return None
    return min(zip(label.codes, label.shares, strict=True), key=lambda pair: (-pair[1], pair[0]))[0]


def point_codes(
    lons: Sequence[float],
    lats: Sequence[float],
    raster_path: Path | str,
    nodata: int = NODATA,
) -> list[int | None]:
    """Return the raster code under each WGS84 point, None outside or on nodata."""
    import rasterio
    from rasterio.warp import transform

    with rasterio.open(raster_path) as src:
        xs, ys = transform(WGS84, src.crs, list(lons), list(lats))
        return _band_codes(src, xs, ys, nodata)


def _band_codes(
    src: DatasetReader, xs: Sequence[float], ys: Sequence[float], nodata: int
) -> list[int | None]:
    """Return the band value under each projected point, None where there is none.

    Each point reads only the block under it, so a worldwide raster read over HTTP
    is never loaded whole.
    """
    xs_arr, ys_arr = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    inside = _inside_mask(xs_arr, ys_arr, src.bounds)
    values = np.full(len(xs_arr), nodata, dtype=np.int64)
    if inside.any():
        points = zip(xs_arr[inside], ys_arr[inside], strict=True)
        values[inside] = [int(value[0]) for value in src.sample(points, indexes=1)]
    return _codes(values, nodata)


def _inside_mask(xs: np.ndarray, ys: np.ndarray, bounds: BoundingBox) -> np.ndarray:
    return np.array([_inside(x, y, bounds) for x, y in zip(xs, ys, strict=True)], dtype=bool)


def _codes(values: np.ndarray, nodata: int) -> list[int | None]:
    return [None if value == nodata else int(value) for value in values]
