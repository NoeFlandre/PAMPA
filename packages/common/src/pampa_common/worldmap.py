"""The look of every static map of the PAMPA datasets, in one place, drawn with matplotlib.

One style for all of them: a paper background, the land in light grey (its H3 cells, so it matches the
hexagons drawn over it), the values on one green ramp (counts in log-spaced bins), signed values on a
green-purple ramp, and a quiet key and caption under the map. The projection is Equal Earth over the maps'
latitudes; a map of one region is framed around it at the shape of the world map. The geometry is in
``world``. Needs the ``maps`` extra.
"""

from __future__ import annotations

import itertools
import textwrap
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon

from pampa_common.world import (
    LATITUDES,
    MAP_RESOLUTION,
    Ring,
    cell_rings,
    equal_earth,
    land_cells,
    outline,
    projected,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar

SURFACE = "#ffffff"  # the paper (the white of the page): background and sea
LAND = "#e3e2de"  # land with no value
TEXT_SECONDARY = "#52514e"  # keys and captions
ACCENT = "#4e7a2c"  # the one flat colour (the pampas green of the site), near the middle of the ramp
CONTRAST = "#7b3f8c"  # a second flat colour against ACCENT: green and purple stay apart for colour-blind eyes
RAMP = ("#b7db9c", "#87c358", "#69a53b", ACCENT, "#416625", "#2f4a1b", "#203212")  # light to dark
DIVERGING = ("#203212", ACCENT, "#b7db9c", "#f2f1ed", "#d9bfe0", CONTRAST, "#4a1f57")  # below / above zero
SIZE, DPI = (12.0, 6.4), 400  # inches, and dots per inch: a resolution-5 cell stays a few pixels wide
LEVELS = 11  # count bins at most
CAPTION_WIDTH = 100  # characters per line of a key or caption: the text stays within the map's width
MARGIN = 3.0  # degrees around a framed region
FONT_SIZE, TICK_SIZE = 9, 8

Extent = tuple[float, float, float, float]  # west, east, south, north, in degrees
_EDGE_POINTS = 91


@dataclass(frozen=True)
class Shapes:
    """Shapes of one kind, as (lon, lat) rings in one flat colour, named in the legend."""

    rings: list[Ring]
    name: str
    colour: str = ACCENT


def new_map(
    extent: Extent | None = None, *, land: np.ndarray | None = None, resolution: int = MAP_RESOLUTION
) -> tuple[Figure, Axes]:
    """An empty map: the paper, the land cells of ``resolution`` (or ``land``) in grey, framed on ``extent``.

    No ``extent``: the whole map, from ±180° over the maps' latitudes.
    """
    fig = Figure(figsize=SIZE, dpi=DPI, facecolor=SURFACE)
    return fig, paint(fig.add_subplot(), extent, land=land, resolution=resolution)


def paint(
    ax: Axes,
    extent: Extent | None = None,
    *,
    land: np.ndarray | None = None,
    resolution: int = MAP_RESOLUTION,
) -> Axes:
    """Make ``ax`` an empty map, as ``new_map`` does: so one figure can hold several maps."""
    ax.set_facecolor(SURFACE)
    rings = _land_rings(resolution) if land is None else cell_rings(land)[0]
    ax.add_collection(_clipped(ax, PolyCollection(rings, facecolors=LAND, edgecolors="none")), autolim=False)
    west, east, south, north = _world_frame() if extent is None else _frame(extent)
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


@cache
def _land_rings(resolution: int) -> list[np.ndarray]:
    return cell_rings(land_cells(resolution))[0]


def _world_frame() -> Extent:
    ring = outline()
    return float(ring[:, 0].min()), float(ring[:, 0].max()), float(ring[:, 1].min()), float(ring[:, 1].max())


def _frame(extent: Extent) -> Extent:
    """The projected box around a region, widened to the shape of the world map and kept on it."""
    west, east, south, north = extent
    lon = np.concatenate(
        [np.linspace(west, east, _EDGE_POINTS)] * 2
        + [np.full(_EDGE_POINTS, west), np.full(_EDGE_POINTS, east)]
    )
    lat = np.concatenate(
        [np.full(_EDGE_POINTS, south), np.full(_EDGE_POINTS, north)]
        + [np.linspace(south, north, _EDGE_POINTS)] * 2
    )
    x, y = equal_earth(lon, np.clip(lat, *LATITUDES))
    left, right, bottom, top = _world_frame()
    ratio = (right - left) / (top - bottom)
    width, height = max(np.ptp(x), np.ptp(y) * ratio), max(np.ptp(y), np.ptp(x) / ratio)
    xs = _centred(x.min(), x.max(), min(width, right - left), (left, right))
    ys = _centred(y.min(), y.max(), min(height, top - bottom), (bottom, top))
    return xs[0], xs[1], ys[0], ys[1]


def _centred(low: float, high: float, size: float, limits: tuple[float, float]) -> tuple[float, float]:
    """An interval of ``size`` around ``low, high``, moved inside ``limits``."""
    start = min(max((low + high - size) / 2, limits[0]), limits[1] - size)
    return start, start + size


def area(lons: Sequence[float], lats: Sequence[float]) -> Extent:
    """The region around points, with ``MARGIN`` degrees on each side, kept on the globe."""
    return (
        max(-180.0, min(lons) - MARGIN),
        min(180.0, max(lons) + MARGIN),
        max(-90.0, min(lats) - MARGIN),
        min(90.0, max(lats) + MARGIN),
    )


def _clipped(ax: Axes, shapes: PolyCollection) -> PolyCollection:
    """``shapes`` cut at the edge of the map, so nothing spills past ±180° or under the key.

    Left out of the figure's tight box: the world's edge, far outside a framed region, would stretch it.
    """
    shapes.set_clip_path(Polygon(outline(), transform=ax.transData))
    shapes.set_clip_box(ax.bbox)  # a framed map: the axes' edge
    shapes.set_in_layout(False)
    return shapes


def draw_cells(ax: Axes, cells: np.ndarray, colours: np.ndarray) -> PolyCollection:
    """The H3 ``cells``, each filled with its row of ``colours`` (RGB or RGBA), on both sides of ±180°."""
    rings, owners = cell_rings(np.asarray(cells, np.uint64))
    picked = np.asarray(colours, float)[owners]
    shapes = PolyCollection(rings, facecolors=picked, edgecolors=picked, linewidths=0.1)
    ax.add_collection(_clipped(ax, shapes), autolim=False)
    return shapes


def ramp(colours: Sequence[str], bins: int) -> ListedColormap:
    """``bins`` colours evenly spaced along ``colours``."""
    return ListedColormap(LinearSegmentedColormap.from_list("ramp", list(colours))(np.linspace(0, 1, bins)))


def counts_map(
    cells: np.ndarray,
    values: np.ndarray,
    path: Path,
    label: str,
    *,
    land: np.ndarray | None = None,
    edges: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    extent: Extent | None = None,
) -> Path:
    """``values`` per H3 cell in bins on the green ramp, with ``label`` under the key.

    The bins are ``edges`` named by ``labels``, by default log-spaced from 1 past the largest value.
    """
    values = np.asarray(values, float)
    if edges is None:
        edges = log_edges(float(values.max()) if values.size else 1, LEVELS)
        labels = edge_labels([int(edge) for edge in edges])
    bins = len(edges) - 1
    norm, cmap = BoundaryNorm(list(edges), bins), ramp(RAMP, bins)
    fig, ax = new_map(extent, land=land)
    draw_cells(ax, cells, cmap(norm(values)))
    _bar(
        fig,
        ax,
        ScalarMappable(norm, cmap),
        label,
        ticks=[(lo + hi) / 2 for lo, hi in itertools.pairwise(edges)],
        labels=labels,
    )
    return save(fig, path)


def rgb_map(
    cells: np.ndarray, colours: np.ndarray, path: Path, text: str, *, land: np.ndarray | None = None
) -> Path:
    """``cells`` coloured by ``colours`` (RGB in [0, 1], or RGBA to fade some), with ``text`` as caption."""
    fig, ax = new_map(land=land)
    draw_cells(ax, cells, colours)
    caption(ax, text)
    return save(fig, path)


def range_map(
    cells: np.ndarray,
    values: np.ndarray,
    limits: tuple[float, float],
    label: str,
    path: Path,
    *,
    land: np.ndarray | None = None,
) -> Path:
    """``cells`` coloured by ``values`` on the green ramp between ``limits``, clipped beyond."""
    cmap = LinearSegmentedColormap.from_list("ramp", list(RAMP))
    return _scaled_map(cells, values, norm=Normalize(*limits), cmap=cmap, label=label, path=path, land=land)


def diverging_map(
    cells: np.ndarray,
    values: np.ndarray,
    limit: float,
    label: str,
    path: Path,
    *,
    land: np.ndarray | None = None,
) -> Path:
    """``cells`` coloured by ``values`` on the two-sided ramp from ``-limit`` to ``limit``, clipped beyond."""
    cmap = LinearSegmentedColormap.from_list("diverging", list(DIVERGING))
    return _scaled_map(
        cells, values, norm=Normalize(-limit, limit), cmap=cmap, label=label, path=path, land=land
    )


def _scaled_map(
    cells: np.ndarray,
    values: np.ndarray,
    *,
    norm: Normalize,
    cmap: LinearSegmentedColormap,
    label: str,
    path: Path,
    land: np.ndarray | None,
) -> Path:
    fig, ax = new_map(land=land)
    draw_cells(ax, cells, cmap(norm(np.asarray(values, float))))
    _bar(fig, ax, ScalarMappable(norm, cmap), label, extend="both")
    return save(fig, path)


def shapes_map(
    layers: Sequence[Shapes],
    path: Path,
    text: str,
    *,
    land: np.ndarray | None = None,
    extent: Extent | None = None,
) -> Path:
    """Layers of (lon, lat) shapes in flat colours, with a legend and ``text`` as caption."""
    fig, ax = new_map(extent, land=land)
    for layer in layers:
        draw_shapes(ax, layer)
    handles = [Patch(color=layer.colour, label=layer.name) for layer in layers]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncols=len(handles),
        frameon=False,
        fontsize=FONT_SIZE,
        labelcolor=TEXT_SECONDARY,
    )
    caption(ax, text, gap=0.09)
    return save(fig, path)


def draw_shapes(ax: Axes, layer: Shapes) -> None:
    """One layer's rings, each on both sides of ±180° if it crosses it."""
    rings = [side for ring in layer.rings for side in projected(*np.asarray(ring, float).T)]
    shapes = PolyCollection(rings, facecolors=layer.colour, edgecolors=layer.colour, linewidths=0.3)
    ax.add_collection(_clipped(ax, shapes), autolim=False)


def _bar(
    fig: Figure,
    ax: Axes,
    mappable: ScalarMappable,
    label: str,
    *,
    ticks: Sequence[float] | None = None,
    labels: Sequence[str] | None = None,
    extend: str = "neither",
) -> Colorbar:
    """The key: a horizontal colour bar under the map, in the quiet style, with ``label`` under it."""
    bar = fig.colorbar(
        mappable, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02, aspect=40, extend=extend
    )
    if ticks is not None:
        bar.set_ticks(list(ticks), labels=list(labels or []))
    bar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=TICK_SIZE, length=0)
    bar.outline.set_visible(False)
    bar.set_label(wrapped(label), color=TEXT_SECONDARY, fontsize=FONT_SIZE)
    return bar


def caption(ax: Axes, text: str, gap: float = 0.02) -> None:
    """``text`` under the map, wrapped, ``gap`` (a share of the map's height) below it."""
    ax.text(
        0.5,
        -gap,
        wrapped(text),
        transform=ax.transAxes,
        ha="center",
        va="top",
        color=TEXT_SECONDARY,
        fontsize=FONT_SIZE,
    )


def wrapped(text: str) -> str:
    """``text`` with each of its lines wrapped to ``CAPTION_WIDTH``."""
    return "\n".join(textwrap.fill(line, CAPTION_WIDTH) for line in text.split("\n"))


DENSE = 2000  # a layer of more cells than this is drawn as pixels in a PDF, as one image
PDF_RASTER_DPI = 200  # those pixels per inch: about 370 at the width of a printed page


def save(fig: Figure, path: Path) -> Path:
    """Write the figure to ``path`` (its folder made if needed) in the format of its suffix, and return it.

    A PDF keeps text, lines and small layers as vectors, and draws each dense layer of cells (the land, the
    data) as pixels: a vector world of H3 cells weighs tens of megabytes and slows any PDF viewer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = path.suffix == ".pdf"
    for layer in _dense_layers(fig) if pdf else []:
        layer.set_rasterized(True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE, dpi=PDF_RASTER_DPI if pdf else "figure")
    return path


def _dense_layers(fig: Figure) -> list[PolyCollection]:
    """The layers of ``fig`` with more than ``DENSE`` cells."""
    return [layer for layer in fig.findobj(PolyCollection) if len(layer.get_paths()) > DENSE]


def log_edges(top: float, levels: int) -> list[int]:
    """Integer bin edges from 1 to past ``top``, spaced evenly in log, at most ``levels`` bins."""
    ratio = max(top, 1) ** (1 / levels)
    last = int(max(top, 1)) + 1
    return [*sorted({e for i in range(levels) if (e := round(ratio**i)) < last}), last]


_UNITS = ((10**9, "B"), (10**6, "M"), (10**3, "K"))


def short(n: int) -> str:
    """3 significant digits past a thousand: ``999``, ``1.91K``, ``12.6K``, ``2M``."""
    return next((f"{n / size:.3g}{unit}" for size, unit in _UNITS if float(f"{n:.3g}") >= size), str(n))


def edge_labels(edges: Sequence[int]) -> list[str]:
    """``1``, ``2-3``, ...: the integers each bin [lo, hi) holds."""
    return [
        short(lo) if hi - lo == 1 else f"{short(lo)}-{short(hi - 1)}" for lo, hi in itertools.pairwise(edges)
    ]
