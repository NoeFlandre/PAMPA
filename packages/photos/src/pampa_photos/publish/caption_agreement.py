"""How alike the two captions of each photo are, against random pairs: the numbers and figures of the card.

`caption_similarity` (see `caption_similarity`) is the cosine of a photo's Gemma and LFM caption embeddings.
Alone it has no scale: two captions in the same style look alike even when they describe different photos. So
each photo is also scored against a random other photo: its Gemma embedding against the LFM embedding of a
photo drawn from the same pair of files (one platform), by one generator seeded with SEED, platforms and files
in name order. The gap between the two is the agreement.

`summary` gathers what the card shows: the photos, both means (all platforms pooled) and a table per
platform. `main` writes it to dataset/caption_agreement.json, with two figures: a histogram of both cosines,
each mean a purple line, and a world map of the mean per H3 cell. The card reads them.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos caption-agreement
      (downloads both caption embedding folders and the index at one revision)
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from pampa_common import clock, worldmap
from pampa_common.files import save_text
from pampa_common.log import counted, say, stage
from pampa_common.rows import rows

from pampa_photos import hub, layout
from pampa_photos.caption import caption_similarity
from pampa_photos.caption.caption_similarity import KEYS, cosine, joined
from pampa_photos.config import work_root
from pampa_photos.publish import maps

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes

SEED = 0
MIN_PHOTOS = 5  # photos an H3 cell (resolution 5) needs to be drawn on the map
SAME_COLOUR = worldmap.ACCENT
RANDOM_COLOUR = "#b4b2ac"
MEAN_COLOUR = worldmap.CONTRAST
GRID = "#e1e0d9"  # the faint grid and spines of the card charts
TAIL = 0.0005  # share of the photos below the left end of the histogram's axis
CHART_SIZE, CHART_DPI = (8.0, 3.0), 200  # inches and dots per inch: wide and short, for a page column
SCHEMA = pl.Schema(
    {
        "platform": pl.String,
        "photo_id": pl.String,
        "caption_similarity": pl.Float32,
        "random_pair": pl.Float32,
    }
)


def _value(frame: pl.DataFrame, expression: pl.Expr) -> float:
    """The number an aggregate `expression` gives over `frame`, 0.0 when there is none (no rows)."""
    return float(frame.select(expression).item() or 0.0)


def pair(gemma: pl.DataFrame, lfm: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """SCHEMA per photo in both frames, in Gemma's order: its own pair and a random pair drawn by `rng`."""
    keys, left, right = joined(gemma, lfm)
    drawn = right[rng.permutation(len(right))]
    return keys.with_columns(
        caption_similarity=pl.Series(cosine(left, right)), random_pair=pl.Series(cosine(left, drawn))
    ).cast(dict(SCHEMA))


def measure(folder: Path, seed: int = SEED) -> pl.DataFrame:
    """`pair` of every photo of a local copy of `caption_embeddings/`, one Gemma file at a time."""
    rng = np.random.default_rng(seed)
    pairs = caption_similarity.file_pairs(folder)
    frames = [pair(gemma, lfm, rng) for gemma, lfm in counted(pairs, "caption files compared")]
    return pl.concat([pl.DataFrame(schema=SCHEMA), *frames])


def by_platform(scores: pl.DataFrame) -> pl.DataFrame:
    """Per platform, by decreasing mean: photos, and the mean, median and 5th percentile of both cosines."""
    similarity = pl.col("caption_similarity")
    return (
        scores.group_by("platform")
        .agg(
            photos=pl.len(),
            mean=similarity.mean(),
            median=similarity.median(),
            p05=similarity.quantile(0.05),
            random_pair_mean=pl.col("random_pair").mean(),
        )
        .sort("mean", "platform", descending=[True, False])
    )


class PlatformAgreement(TypedDict):
    """One row of `by_platform`."""

    platform: str
    photos: int
    mean: float
    median: float
    p05: float
    random_pair_mean: float


class Agreement(TypedDict):
    """The caption agreement that the card shows."""

    photos: int
    mean: float
    random_mean: float
    platforms: list[PlatformAgreement]


class DatedAgreement(Agreement):
    """What dataset/caption_agreement.json holds: also the version of the dataset, and the day."""

    revision: str
    measured: str


def summary(scores: pl.DataFrame) -> Agreement:
    """What the card shows, as plain JSON values."""
    return {
        "photos": scores.height,
        "mean": _value(scores, pl.col("caption_similarity").mean()),
        "random_mean": _value(scores, pl.col("random_pair").mean()),
        "platforms": rows(by_platform(scores), PlatformAgreement),
    }


def write_summary(data: DatedAgreement, path: Path) -> Path:
    """Write `data` to `path` as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return path


def histogram(scores: pl.DataFrame, path: Path) -> Path:
    """Both cosines of every photo, all platforms pooled, as two overlaid histograms in a wide, short chart.

    Each mean is a purple line, named at its top: dashed for the random pairs, solid for the same photo.
    """
    low = _value(scores, pl.min_horizontal(pl.col("caption_similarity", "random_pair").min()))
    bins = np.linspace(np.floor(low * 20) / 20, 1.0, 121).tolist()
    fig = Figure(figsize=CHART_SIZE, dpi=CHART_DPI, facecolor=worldmap.SURFACE)
    ax = fig.add_subplot()
    ax.set_facecolor(worldmap.SURFACE)
    for column, colour, label, line in (
        ("random_pair", RANDOM_COLOUR, "random pair, same platform", "--"),
        ("caption_similarity", SAME_COLOUR, "same photo", "-"),
    ):
        mean = _value(scores, pl.col(column).mean())
        ax.hist(scores[column].to_numpy(), bins=bins, color=colour, alpha=0.85, label=label, zorder=2)
        ax.axvline(mean, color=MEAN_COLOUR, linestyle=line, linewidth=1.2, zorder=3)
        ax.annotate(
            f"mean {mean:.3f}",
            (mean, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.5,
            color=MEAN_COLOUR,
        )
    tail = _value(scores, pl.min_horizontal(pl.col("caption_similarity", "random_pair").quantile(TAIL)))
    ax.set_xlim(np.floor(tail * 20) / 20, 1.0)  # the empty far left tail (TAIL of the photos) is left out
    _chart_axes(ax)
    return worldmap.save(fig, path)


def _chart_axes(ax: Axes) -> None:
    """Light axes in the style of the other card charts: grey text, a faint grid, no top or right spine."""
    ax.set_xlabel("Cosine of the Gemma and LFM caption embeddings", color=worldmap.TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("Photos", color=worldmap.TEXT_SECONDARY, fontsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:,.0f}k" if value else "0"))
    ax.tick_params(colors=worldmap.TEXT_SECONDARY, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=worldmap.TEXT_SECONDARY)


def cell_means(scores: pl.DataFrame, points: pl.DataFrame, min_photos: int = MIN_PHOTOS) -> pl.DataFrame:
    """Per H3 cell (maps.CELL_RESOLUTION) with at least `min_photos` photos: `photos` and `mean` similarity.

    `points` has KEYS, `lat` and `lon`.
    """
    placed = maps.with_h3_cells(scores.join(points.select(*KEYS, "lat", "lon"), on=KEYS, how="inner"))
    return (
        placed.group_by("h3_cell")
        .agg(photos=pl.len(), mean=pl.col("caption_similarity").mean())
        .filter(pl.col("photos") >= min_photos)
        .sort("h3_cell")
    )


def similarity_map(scores: pl.DataFrame, points: pl.DataFrame, path: Path) -> Path:
    """The mean similarity per H3 cell, coloured between its 2nd and 98th percentiles over the cells."""
    cells = cell_means(scores, points)
    means = cells["mean"].to_numpy()
    low, high = np.percentile(means, [2, 98]) if len(means) else (0.0, 1.0)
    return worldmap.range_map(
        cells["h3_cell"].to_numpy(),
        means,
        (float(low), float(max(high, low + 1e-6))),
        f"Mean cosine of the two caption embeddings per H3 cell (resolution {maps.CELL_RESOLUTION}), cells "
        f"with at least {MIN_PHOTOS} photos. Light grey: land with no value.",
        path,
    )


def main() -> None:
    """Measure every photo, then write the card's summary and figures into dataset/."""
    work = work_root()
    revision = hub.Hub().revision(hub.REPO, hub.head())
    scores = measure(caption_similarity.download(work, revision))
    local = hub.download_folders(["index"], work / "caption-agreement-hub", revision)
    points = pl.scan_parquet(local / "index" / "*.parquet").select(*KEYS, "lat", "lon").collect()
    data: DatedAgreement = {
        "revision": revision,
        "measured": clock.now().date().isoformat(),
        **summary(scores),
    }
    card_dir = maps.ASSETS.parent
    write_summary(data, card_dir / layout.CAPTION_AGREEMENT)
    with stage("figures of the agreement"):
        histogram(scores, card_dir / layout.CAPTION_AGREEMENT_HISTOGRAM)
        similarity_map(scores, points, card_dir / layout.CAPTION_AGREEMENT_MAP)
    mean, random = data["mean"], data["random_mean"]
    say(f"caption agreement: {data['photos']:,} photos, mean {mean:.3f}, random pairs {random:.3f}")
