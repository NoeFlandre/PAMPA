"""Matplotlib rendering of the card's bar charts, in the colours of the maps (``pampa_common.worldmap``).

Excluded from mutation testing; the figures are checked by looking at them.
"""

import math
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
from pampa_common import worldmap
from pampa_common.worldmap import ACCENT as BAR
from pampa_common.worldmap import RAMP, SURFACE, TEXT_SECONDARY

TEXT = "#0b0b0b"


def _figure(width: float, height: float, dpi: int = 200) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    return fig, ax


def _save(fig: Figure, path: Path) -> Path:
    """Write the chart in the format the suffix of ``path`` names (PNG, or PDF for print)."""
    worldmap.save(fig, path)
    plt.close(fig)
    return path


MILLION = 1_000_000
THOUSAND = 1_000


def _count(value: float) -> str:
    """A count in a few characters: 26.1M, 929k, 52."""
    if value >= MILLION:
        return f"{value / MILLION:.1f}M"
    return f"{value / THOUSAND:.0f}k" if value >= THOUSAND else f"{value:,.0f}"


def language_bars(top: pl.DataFrame, path: Path, *, titled: bool = True) -> Path:
    """Columns of sentences per language label (language + script), largest first, each named by its code.

    Without ``titled``, the chart has no title: a caption says what it shows.
    """
    fig, ax = _figure(8, 3)
    codes, values = top["language"].to_list(), top["sentences"].to_list()
    ax.bar(range(top.height), values, color=BAR, width=0.72)
    for x, value in enumerate(values):
        ax.text(x, value, _count(value), ha="center", va="bottom", fontsize=6.5, color=TEXT_SECONDARY)
    ax.set_xticks(range(top.height), codes, rotation=45, ha="right", fontsize=7.5, color=TEXT)
    ax.set_xlim(-0.6, top.height - 0.4)
    if titled:
        ax.set_title(
            f"Sentences per language label (language + script), top {top.height}",
            loc="left",
            fontsize=10,
            color=TEXT,
        )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: f"{y / MILLION:g}M" if y >= MILLION else f"{y:,.0f}")
    )
    ax.tick_params(axis="y", colors=TEXT_SECONDARY, labelsize=7)
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_SECONDARY)
    return _save(fig, path)


AREA_TICKS = {
    1.0: "1 m²",
    1e2: "100 m²",
    1e4: "1 ha",
    1e6: "1 km²",
    1e8: "100 km²",
    1e10: "10,000 km²",
    1e12: "1M km²",
    1e14: "100M km²",
}


def _log_counts(ax: Axes, largest: int) -> None:
    """A log axis of counts up to ``largest``, a tick per power of ten, with room above the highest bar."""
    ax.set_yscale("log")
    ax.set_ylim(0.7, 3 * largest)  # from under 1, so that a bin of one polygon has a bar
    ticks = [10**power for power in range(len(str(largest)))]
    ax.set_yticks(ticks, [_count(tick) for tick in ticks])


def area_histogram(bins: pl.DataFrame, median_m2: float, path: Path, *, titled: bool = True) -> Path:
    """Polygons per bin of area, both axes in log scale, the median marked, titled as ``language_bars``.

    The counts are in log scale so that the few largest polygons show next to the many small ones.
    """
    fig, ax = _figure(8, 3.2)
    lower, upper = bins["lower_m2"].to_numpy(), bins["upper_m2"].to_numpy()
    counts = bins["polygons"].to_numpy()
    ax.bar(lower, counts, width=upper - lower, align="edge", color=BAR, linewidth=0)
    ax.set_xscale("log")
    _log_counts(ax, int(counts.max()))
    ticks = [t for t in AREA_TICKS if lower[0] <= t <= upper[-1]]
    ax.set_xticks(ticks, [AREA_TICKS[t] for t in ticks])
    ax.minorticks_off()
    ax.axvline(median_m2, color=TEXT, linewidth=1, linestyle="--")
    ax.text(median_m2, ax.get_ylim()[1], " median", va="top", fontsize=8, color=TEXT)
    if titled:
        ax.set_title(
            f"Polygons with text per area, {int(bins['polygons'].sum()):,} polygons",
            loc="left",
            fontsize=10,
            color=TEXT,
        )
    ax.set_xlabel("area (log scale)", fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylabel("polygons (log scale)", fontsize=8, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(TEXT_SECONDARY)
    return _save(fig, path)


SCORING = "#898781"  # scoring models are context: neutral grey under the green generative ones
GRID = "#e1e0d9"
FRONTIER_LINE = RAMP[-2]
CROWD = 0.55  # frontier models below this accuracy sit too close together to name beside their point
DROP_TOP, DROP_STEP = 0.482, 0.02  # their names, in rows under the chance line, in data units
NEAR = 0.02  # a frontier name goes above its point when the previous one is this close in accuracy


def pareto_frontier(points: pl.DataFrame, frontier: pl.DataFrame, path: Path) -> Path:
    """Balanced accuracy against total parameters, the frontier joined by a line and named in a column."""
    fig, ax = _figure(8, 3.6)
    for generative, colour, label in ((False, SCORING, "Scoring"), (True, BAR, "Generative")):
        group = points.filter(pl.col("generative") == generative)
        ax.scatter(
            group["parameters"] / 1e9,
            group["balanced_accuracy"],
            s=46,
            color=colour,
            edgecolors=SURFACE,
            linewidths=1.0,
            zorder=3,
            label=label,
        )
    ax.plot(
        frontier["parameters"] / 1e9,
        frontier["balanced_accuracy"],
        color=FRONTIER_LINE,
        linewidth=1.4,
        zorder=2,
        label="Pareto frontier",
    )
    _pareto_axes(ax)
    _name_frontier(ax, frontier)
    return _save(fig, path)


def _pareto_axes(ax: Axes) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.1, 40)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0.1B", "0.3B", "1B", "3B", "10B", "30B"])
    ax.minorticks_off()
    ax.set_ylim(0.385, 0.82)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8], ["0.5", "0.6", "0.7", "0.8"])
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.axhline(0.5, color=SCORING, linewidth=0.8, zorder=1)
    ax.text(
        0.99,
        0.5,
        "chance",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8,
        color=SCORING,
    )
    ax.set_xlabel("Total parameters (log scale)", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Balanced accuracy\n(mean of 85 languages)", color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TEXT_SECONDARY)


def _name_frontier(ax: Axes, frontier: pl.DataFrame) -> None:
    """Name each frontier model beside its point, or for the crowded low end on a line dropped from it.

    The crowded names go in rows under the chance line, the largest model on top, each just right of its
    drop line: drop lines are vertical, so they cross neither each other nor a name.
    """
    _name_crowd(ax, frontier.filter(pl.col("balanced_accuracy") < CROWD))
    _name_beside(ax, frontier)


def _name_crowd(ax: Axes, crowd: pl.DataFrame) -> None:
    for row, point in enumerate(crowd.sort("parameters", "model_id", descending=True).iter_rows(named=True)):
        x, y = point["parameters"] / 1e9, DROP_TOP - row * DROP_STEP
        ax.plot([x, x], [y, point["balanced_accuracy"]], color=SCORING, linewidth=0.6, zorder=1.5)
        ax.text(x * 1.03, y, _short(point["model_id"]), ha="left", va="center", fontsize=7.5, color=TEXT)


def _name_beside(ax: Axes, frontier: pl.DataFrame) -> None:
    previous = CROWD
    for point in frontier.filter(pl.col("balanced_accuracy") >= CROWD).iter_rows(named=True):
        accuracy = point["balanced_accuracy"]
        above = accuracy - previous < NEAR or accuracy == frontier["balanced_accuracy"].max()
        ax.annotate(
            _short(point["model_id"]),
            xy=(point["parameters"] / 1e9, accuracy),
            xytext=(-2, 6) if above else (-7, 0),
            textcoords="offset points",
            ha="right",
            va="bottom" if above else "center",
            fontsize=7.5,
            color=TEXT,
        )
        previous = accuracy


def _short(model_id: str) -> str:
    return model_id.rpartition("/")[2]


TRANSLATION_PANELS = {"chrf_pp": "chrF++", "comet22": "COMET-22", "metricx24": "MetricX-24 (lower is better)"}
# Where a name may go from its point: rings of growing radius (points), each tried at these angles (degrees),
# beside first, then above and below. A name beyond the first ring gets a thin line back to its point.
RADII, ANGLES = (6, 11, 17), (0, 180, 35, 145, -35, -145, 90, -90)
PLACES = tuple(
    (radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle)), angle)
    for radius in RADII
    for angle in ANGLES
)


def translation_pareto(
    points: pl.DataFrame, frontiers: Mapping[str, pl.DataFrame], higher: Mapping[str, bool], path: Path
) -> Path:
    """One panel per metric of the translation benchmark against model size, better always upward.

    ``higher`` tells whether more is better on each metric. Every model is a grey point, the frontier a green
    line through green points, and the corpus's model (``chosen`` in ``points``) a ring. The frontier models
    and the corpus's model are named where the name overlaps no other name or point.
    """
    fig, axes = plt.subplots(1, len(TRANSLATION_PANELS), figsize=(8, 2.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    for ax, (metric, label) in zip(axes, TRANSLATION_PANELS.items(), strict=True):
        _translation_panel(ax, points, frontiers[metric], metric, label, higher=higher[metric])
    fig.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=SCORING, markersize=5, label="Model"),
            Line2D(
                [],
                [],
                marker="o",
                color=FRONTIER_LINE,
                markerfacecolor=BAR,
                markersize=5,
                label="Pareto frontier",
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="none",
                markeredgecolor=TEXT,
                markersize=8,
                label="Model used for the corpus",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_SECONDARY,
    )
    fig.tight_layout(w_pad=1.6)
    legend = fig.legends[0].get_window_extent(fig.canvas.get_renderer())  # ty: ignore[missing-attribute]
    for ax, metric in zip(axes, TRANSLATION_PANELS, strict=True):
        named = points.filter(pl.col("model").is_in(frontiers[metric]["model"]) | pl.col("chosen"))
        _place_names(ax, named, points, frontiers[metric], metric, legend=legend)
    return _save(fig, path)


def _translation_panel(
    ax: Axes, points: pl.DataFrame, frontier: pl.DataFrame, metric: str, label: str, *, higher: bool
) -> None:
    ax.set_facecolor(SURFACE)
    size = points["parameters"] / 1e9
    ax.scatter(size, points[metric], s=22, color=SCORING, edgecolors=SURFACE, linewidths=0.6, zorder=3)
    ax.plot(frontier["parameters"] / 1e9, frontier[metric], color=FRONTIER_LINE, linewidth=1.2, zorder=2)
    ax.scatter(frontier["parameters"] / 1e9, frontier[metric], s=24, color=BAR, edgecolors=SURFACE,
               linewidths=0.6, zorder=4)  # fmt: skip
    chosen = points.filter("chosen")
    ax.scatter(chosen["parameters"] / 1e9, chosen[metric], s=80, facecolors="none", edgecolors=TEXT,
               linewidths=0.9, zorder=5)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlim(0.8, 50)
    ax.set_xticks([1, 3, 10, 30], ["1B", "3B", "10B", "30B"])
    ax.minorticks_off()
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    low, high = float(points[metric].min()), float(points[metric].max())  # ty: ignore[invalid-argument-type]
    pad = (high - low) * 0.1
    worst, best = (low - 3 * pad, high + 2 * pad) if higher else (high + 3 * pad, low - 2 * pad)
    ax.set_ylim(worst, best)  # room around the models for their names, and better is up on every panel
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_title(label, loc="left", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Total parameters (log scale)", color=TEXT_SECONDARY, fontsize=7.5)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7.5, length=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)


def _place_names(
    ax: Axes, named: pl.DataFrame, points: pl.DataFrame, frontier: pl.DataFrame, metric: str, *, legend: Bbox
) -> None:
    """Name each model of ``named`` at the first free place around its point.

    Free: clear of other names, points, the frontier line and the ``legend``, and the line back to the point
    clear of other names and the ``legend``.

    A name must also stay inside the panel. The places are tried nearest first, so a name sits by its point.
    """
    taken = [legend, *_obstacles(ax, points, frontier, metric)]
    names = [legend]  # what a name with its line must keep clear of
    for row in named.sort("parameters", "label", descending=True).iter_rows(
        named=True
    ):  # the crowded top right first
        xy = (row["parameters"] / 1e9, row[metric])
        if not any(_name(ax, row["label"], xy, place, taken=taken, names=names) for place in PLACES):
            raise ValueError(f"no free place to name {row['label']} on {metric}")


def _obstacles(ax: Axes, points: pl.DataFrame, frontier: pl.DataFrame, metric: str) -> list[Bbox]:
    """The boxes of the points, the ring of the corpus's model and the frontier line."""
    boxes = [_box(ax, x, y, MARKER) for x, y in _xy(points, metric)]
    boxes += [_box(ax, x, y, RING) for x, y in _xy(points.filter("chosen"), metric)]
    return boxes + [_box(ax, x, y, LINE) for x, y in _along(_xy(frontier, metric))]


def _name(
    ax: Axes,
    label: str,
    xy: tuple[float, float],
    place: tuple[float, float, float],
    *,
    taken: list[Bbox],
    names: list[Bbox],
) -> bool:
    """Name ``xy`` at ``place`` if it is free, then mark it taken. Tells whether it was."""
    renderer = ax.figure.canvas.get_renderer()  # ty: ignore[missing-attribute]  (every figure here is Agg's)
    text = _annotation(ax, label, xy, place)
    text.update_positions(renderer)
    box = Text.get_window_extent(text, renderer)  # the name alone, not its line back to the point
    whole = text.get_window_extent(renderer)  # the name and its line
    if _within(box, ax.get_window_extent(renderer)) and _clear(box, taken) and _clear(whole, names):
        taken.append(box)
        names.append(whole)
        return True
    text.remove()
    return False


def _annotation(
    ax: Axes, label: str, xy: tuple[float, float], place: tuple[float, float, float]
) -> Annotation:
    dx, dy, angle = place
    line = {"arrowstyle": "-", "color": SCORING, "linewidth": 0.5, "shrinkA": 1, "shrinkB": 4}
    return ax.annotate(
        label,
        xy=xy,
        xytext=(dx, dy),
        textcoords="offset points",
        ha=_side(angle),
        va="center" if angle in (0, 180) else "bottom" if angle > 0 else "top",
        fontsize=6.5,
        color=TEXT,
        arrowprops=line if math.hypot(dx, dy) > RADII[0] else None,
    )


def _side(angle: float) -> str:
    return "left" if abs(angle) < VERTICAL else "right" if abs(angle) > VERTICAL else "center"


def _within(box: Bbox, frame: Bbox) -> bool:
    return frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1


def _clear(box: Bbox, others: list[Bbox]) -> bool:
    return not any(box.overlaps(other) for other in others)


MARKER, RING, LINE = 3.5, 5.5, 1.0  # half-widths, in points, of what a name must keep clear of
VERTICAL = 90


def _xy(points: pl.DataFrame, metric: str) -> list[tuple[float, float]]:
    return list(zip((points["parameters"] / 1e9).to_list(), points[metric].to_list(), strict=True))


def _along(line: list[tuple[float, float]], steps: int = 40) -> list[tuple[float, float]]:
    """Points along a polyline drawn on a log x axis, ``steps`` per segment."""
    return [
        (x0 * (x1 / x0) ** (i / steps), y0 + (y1 - y0) * i / steps)
        for (x0, y0), (x1, y1) in pairwise(line)
        for i in range(steps + 1)
    ]


def _box(ax: Axes, x: float, y: float, half: float) -> Bbox:
    """The screen box ``half`` points around a data point."""
    cx, cy = ax.transData.transform((x, y))
    pixels = half * ax.figure.dpi / 72
    return Bbox.from_extents(cx - pixels, cy - pixels, cx + pixels, cy + pixels)
