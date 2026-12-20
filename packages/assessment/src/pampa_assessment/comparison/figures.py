"""The root card's result charts, drawn from the scores, in green, white and grey on white.

- ``assets/results/signal.png``: for each eval's best pool, level-1 micro and macro F1 of the
  majority class, nearest neighbours by location alone, nearest neighbours by text and the
  language model, each with its 95% interval.
- ``assets/results/by_k.png``: the same pools, level-1 micro and macro F1 of both nearest neighbours
  against k, with the majority class and the language model, which do not depend on k, as flat lines.
- ``assets/results/texts.png``: what changes the signal, per eval and labeller: sentences
  labelled as describing land use against the others, and non-English machine-translated sentences against
  English sentences of the same cells (language model, level-1 micro F1, 95% intervals).
- ``assets/results/held_out.png``: the held-out test regions of the nearest neighbours, one map per
  task (WorldCover over the world, then EUNIS over Europe), from the best corpus-sentence pool of each.

The points come from ``comparison.chart_rows``; this module only draws them.

Series tell apart by colour, fill and marker shape at once, so no reading rests on colour
alone: the language model is solid green, the readings that never use a model are white with a
green or grey edge, and the majority class, a baseline, is a tick.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pampa_common.worldmap import ACCENT

from pampa_assessment.card import EVALS
from pampa_assessment.comparison.chart_rows import (
    Curve,
    Point,
    Rows,
    k_curves,
    landuse_rows,
    short_name,
    signal_points,
    translated_rows,
)
from pampa_assessment.comparison.headline import best_pools
from pampa_assessment.knn import KS
from pampa_assessment.worldmap import split_panels

if TYPE_CHECKING:
    import polars as pl
    from matplotlib.axes import Axes

    from pampa_assessment.comparison.pools import Variant

SIGNAL_FIGURE = "assets/results/signal.png"
BY_K_FIGURE = "assets/results/by_k.png"
TEXTS_FIGURE = "assets/results/texts.png"
HELD_OUT_FIGURE = "assets/results/held_out.png"
DPI = 150
FONT = 11
# The project's map green, its grey, and the white of the page.
GREEN, GREY, WHITE = ACCENT, "#8b93a5", "#ffffff"
TEXT, RULE = "#1f2933", "#e3e6eb"  # labels and the grid, on white
MEASURES = (("micro_f1", "Micro F1, level 1"), ("macro_f1", "Macro F1, level 1"))
# A series: its name, line colour, marker and marker fill.
Style = tuple[str, str, str, str]
# The series of a chart, in drawing order.
Series = tuple[Style, ...]


def card_figures(pools: list[Variant]) -> dict[str, bytes]:
    """Return the root card's result charts, by their path in the dataset: no map without neighbours."""
    figures = {
        SIGNAL_FIGURE: signal_figure(pools),
        BY_K_FIGURE: by_k_figure(pools),
        TEXTS_FIGURE: texts_figure(pools),
    }
    if panels := held_out_panels(pools):
        figures[HELD_OUT_FIGURE] = _png(split_panels(panels))
    return figures


def signal_figure(pools: list[Variant]) -> bytes:
    """Draw each eval's best pool: the two baselines and the two readings of the text."""
    best = best_pools(pools)
    figure = Figure(figsize=(11.0, 1.0 + 0.9 * len(best)), dpi=DPI, facecolor=WHITE)
    panels = figure.subplots(1, len(MEASURES), sharey=True)
    for axes, (metric, label) in zip(panels, MEASURES, strict=True):
        rows = [(f"{heading}\n{short_name(pool)}", signal_points(pool, metric)) for heading, pool in best]
        _dots(axes, rows, label)
    _legend(panels[0], SIGNAL_SERIES, len(SIGNAL_SERIES), figure)
    return _png(figure)


# The signal chart's series, from the least to the most informed: name, colour, marker.
SIGNAL_SERIES = (
    ("Majority class", GREY, "|", GREY),
    ("Location only", GREY, "D", WHITE),
    ("Text, nearest neighbours", GREEN, "o", WHITE),
    ("Text, language model", GREEN, "s", GREEN),
)


# The tasks of the held-out map, in its order: the world first, then Europe.
HELD_OUT_TASKS = (("worldcover", "WorldCover land cover"), ("eunis", "EUNIS habitats"))


def held_out_panels(pools: list[Variant]) -> list[tuple[str, pl.DataFrame]]:
    """Return a lettered title and the KNN regions of each task's best corpus-sentence pool.

    The best pool is the signal chart's. Pools of one task hold out nearly the same regions, so one
    pool stands for its task. A task whose best pool has no nearest neighbours is left out.
    """
    regions = _sentence_regions(pools)
    named = [(name, regions[task]) for task, name in HELD_OUT_TASKS if task in regions]
    return [(f"({letter}) {name}", split) for letter, (name, split) in zip("ab", named, strict=False)]


def _sentence_regions(pools: list[Variant]) -> dict[str, pl.DataFrame]:
    """Return the KNN regions of each task's best corpus-sentence pool, by task."""
    best = [pool for _, pool in best_pools(pools) if pool.unit == "sentence"]
    return {pool.task: pool.knn.regions for pool in best if pool.knn is not None}


def by_k_figure(pools: list[Variant]) -> bytes:
    """Return ``by_k_chart`` as a PNG."""
    return _png(by_k_chart(pools))


def by_k_chart(pools: list[Variant]) -> Figure:
    """Draw each eval's best pool against k: one row of panels, one per eval, in the order of ``EVALS``."""
    headings = [heading for _, _, heading in EVALS]
    figure = Figure(figsize=(14.0, 3.7), dpi=DPI, facecolor=WHITE)
    row = figure.subplots(1, len(headings), gridspec_kw={"wspace": 0.22})
    for heading, pool in best_pools(pools):
        _k_panel(row[headings.index(heading)], f"{heading}\n{short_name(pool)}", pool)
    for axes in row:
        axes.set_xlabel("Neighbours k (log scale)", color=TEXT, fontsize=FONT)
    row[0].set_ylabel("F1, level 1", color=TEXT, fontsize=FONT)
    figure.subplots_adjust(left=0.05, right=0.99, bottom=0.17, top=0.72)
    _k_legend(figure)
    return figure


def _k_panel(axes: Axes, title: str, pool: Variant) -> None:
    """Draw one pool's series against k, micro then macro F1."""
    for metric, dashes in K_METRICS:
        for style, curve in zip(K_SERIES, k_curves(pool, metric), strict=True):
            if curve:
                _curve(axes, curve, style, dashes)
    axes.set_title(title, color=TEXT, fontsize=FONT, loc="left")
    _k_axes(axes)


# The k chart's series, in drawing order: name, colour, marker (None for a flat line), line width and
# the opacity of the line, then of its interval band.
KStyle = tuple[str, str, str | None, float, float, float]
K_SERIES: tuple[KStyle, ...] = (
    ("Majority class", GREY, None, 1.2, 0.55, 0.12),
    ("Location only, nearest neighbours", GREY, "D", 1.8, 1.0, 0.18),
    ("Text, nearest neighbours", GREEN, "o", 2.2, 1.0, 0.18),
    ("Text, language model", GREEN, None, 1.4, 0.45, 0.10),
)
# Each metric of the k chart and its line style: micro solid, macro dashed.
K_METRICS = (("micro_f1", "-"), ("macro_f1", (0, (4, 2.5))))


def _curve(axes: Axes, curve: Curve, style: KStyle, dashes: str | tuple[int, tuple[float, float]]) -> None:
    """Draw one series against k: its line, its markers if it has any, and its 95% band."""
    _, colour, marker, width, alpha, band = style
    ks, points = zip(*curve, strict=True)
    values, lows, highs = zip(*points, strict=True)
    axes.fill_between(ks, lows, highs, color=colour, alpha=band, linewidth=0)
    axes.plot(
        ks,
        values,
        color=colour,
        alpha=alpha,
        linewidth=width,
        linestyle=dashes,
        marker=marker,
        markersize=5.5,
        markerfacecolor=WHITE,
        markeredgecolor=colour,
        markeredgewidth=1.5,
        zorder=2 + 2 * (marker is not None),
    )


def _k_axes(axes: Axes) -> None:
    """Label k at the values the neighbours run at, on a log scale, and style the panel."""
    axes.set_xscale("log")
    axes.set_xticks(list(KS), [str(k) for k in KS])
    axes.minorticks_off()
    axes.set_xlim(KS[0] * 0.85, KS[-1] * 1.2)
    axes.set_ylim(0, None)
    _style(axes)
    axes.tick_params(axis="y", length=3.5)
    axes.spines["left"].set_visible(True)
    axes.grid(axis="x", visible=False)
    axes.grid(axis="y", color=RULE, linewidth=0.8)


def _k_legend(figure: Figure) -> None:
    """Name the series and the two line styles above the panels."""
    handles = [
        Line2D(
            [],
            [],
            color=colour,
            alpha=alpha,
            linewidth=width,
            marker=marker,
            markersize=5.5,
            markerfacecolor=WHITE,
            markeredgecolor=colour,
            markeredgewidth=1.5,
        )
        for _, colour, marker, width, alpha, _ in K_SERIES
    ]
    handles += [Line2D([], [], color=TEXT, linewidth=1.6, linestyle=dashes) for _, dashes in K_METRICS]
    names = [*(name for name, *_ in K_SERIES), "Micro F1", "Macro F1"]
    figure.legend(
        handles,
        names,
        loc="upper center",
        ncols=len(names),
        frameon=False,
        labelcolor=TEXT,
        fontsize=FONT,
        bbox_to_anchor=(0.5, 1.0),
    )


def texts_figure(pools: list[Variant]) -> bytes:
    """The PNG of ``texts_chart``."""
    return _png(texts_chart(pools))


def texts_chart(pools: list[Variant]) -> Figure:
    """Draw the language model's micro F1 on the land-use split and on translated sentences."""
    panels = [(landuse_rows(pools), LANDUSE_SERIES), (translated_rows(pools), TRANSLATED_SERIES)]
    figure = Figure(figsize=(12.0, 1.0 + 0.7 * max(len(rows) for rows, _ in panels)), dpi=DPI)
    figure.set_facecolor(WHITE)
    grid = figure.subplots(1, 2, sharey=True, gridspec_kw={"wspace": 0.3})
    for axes, (rows, series), title in zip(grid, panels, TEXTS_TITLES, strict=True):
        _dots(
            axes,
            rows,
            "Micro F1, level 1: language model (dots), majority class (ticks)",
            series,
            joined=True,
        )
        _legend(axes, tuple(style for style in series if style[2] != "|"), 2)
        axes.set_title(title, color=TEXT, fontsize=FONT + 1, pad=34)
    return figure


# Each group of the texts chart: its majority class as a tick, then the language model as a dot.
LANDUSE_SERIES = (
    ("Majority class, other sentences", GREY, "|", GREY),
    ("Does not describe land use", GREY, "o", WHITE),
    ("Majority class, land-use sentences", GREEN, "|", GREEN),
    ("Describes land use", GREEN, "o", GREEN),
)
TEXTS_TITLES = ("Labelled as describing land use, or not", "Non-English and machine-translated, or English")
TRANSLATED_SERIES = (
    ("Majority class, English", GREY, "|", GREY),
    ("English, same cells", GREY, "o", WHITE),
    ("Majority class, non-English", GREEN, "|", GREEN),
    ("Non-English, machine-translated", GREEN, "o", GREEN),
)


def _dots(
    axes: Axes, rows: Rows, label: str, series: Series = SIGNAL_SERIES, *, joined: bool = False
) -> None:
    """Draw one row per entry, top first: each series as a marker with its interval as a thin line.

    ``joined`` links a row's markers with a faint line, to read a change from one to the next.
    """
    for y, (_, points) in enumerate(reversed(rows)):
        _row(axes, y, _shown(series, points), joined=joined)
    axes.set_yticks(range(len(rows)), [name for name, _ in reversed(rows)])
    axes.set_xlabel(label, color=TEXT, fontsize=FONT)
    axes.set_xlim(0, None)
    axes.set_ylim(-0.6, len(rows) - 0.4)
    _style(axes)


def _shown(series: Series, points: list[Point | None]) -> list[tuple[Style, Point]]:
    """Return each series with its point, leaving out the series a row has no point for."""
    return [(style, point) for style, point in zip(series, points, strict=True) if point is not None]


def _row(axes: Axes, y: int, shown: list[tuple[Style, Point]], *, joined: bool) -> None:
    """Draw one row's points, linked by a faint line when ``joined``."""
    if joined:
        _link(axes, y, [point for (_, _, marker, _), point in shown if marker != "|"])
    for style, point in shown:
        _marker(axes, (y, point), style)


def _link(axes: Axes, y: int, points: list[Point]) -> None:
    """Link a row's lowest and highest values with a faint thick line."""
    values = [value for value, _, _ in points]
    axes.plot([min(values), max(values)], [y, y], color=RULE, linewidth=3, zorder=1)


def _marker(axes: Axes, at: tuple[int, Point], style: Style) -> None:
    """Draw one value with its interval; a tick marker is drawn as a thick bar."""
    y, (value, low, high) = at
    name, colour, marker, fill = style
    axes.plot([low, high], [y, y], color=colour, linewidth=1.5, solid_capstyle="round", zorder=2)
    tick = marker == "|"
    axes.plot(
        value,
        y,
        marker=marker,
        markersize=16 if tick else 9,
        color=fill,
        markeredgecolor=colour,
        markeredgewidth=3 if tick else 1.8,
        linestyle="none",
        label=name,
        zorder=3,
    )


def _legend(axes: Axes, series: Series, columns: int, figure: Figure | None = None) -> None:
    """Name the series above ``axes``, or above the whole ``figure`` when given, in ``columns``."""
    handles = [
        axes.plot(
            [],
            [],
            marker=marker,
            markersize=9,
            color=fill,
            markeredgecolor=colour,
            markeredgewidth=3 if marker == "|" else 1.8,
            linestyle="none",
        )[0]
        for _, colour, marker, fill in series
    ]
    names = [name for name, *_ in series]
    where = {
        "loc": "lower center",
        "ncols": columns,
        "frameon": False,
        "labelcolor": TEXT,
        "fontsize": FONT,
    }
    if figure is not None:
        figure.legend(handles, names, bbox_to_anchor=(0.5, figure.subplotpars.top + 0.01), **where)
    else:
        axes.legend(handles, names, bbox_to_anchor=(0.5, 1.0), **where)


def _style(axes: Axes) -> None:
    axes.set_facecolor(WHITE)
    axes.tick_params(colors=TEXT, labelsize=FONT)
    axes.tick_params(axis="y", length=0)
    for spine in axes.spines.values():
        spine.set_color(RULE)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.grid(axis="x", color=RULE, linewidth=0.8)
    axes.set_axisbelow(True)


def _png(figure: Figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor=WHITE, bbox_inches="tight")
    return buffer.getvalue()
