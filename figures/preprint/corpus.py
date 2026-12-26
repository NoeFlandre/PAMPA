"""The report's Corpus figures, drawn by ``pampa_corpus`` from PAMPA-Corpus at REVISION, as vector PDF.

Writes, into this folder (or OUTPUT_DIR):

- ``map_with_text_regardless_labels.pdf``: sentences per H3 cell, every sentence
- ``map_landuse_LFM.pdf``: sentences per H3 cell, those LFM2.5 labels as describing land use
- ``languages.pdf``: sentences of the 20 largest language labels
- ``areas.pdf``: polygons with text per area, both axes in log scale
- ``pareto-frontier.pdf``: the relevance benchmark, accuracy against model size
- ``translation_pareto.pdf``: the translation benchmark, each metric against model size

They are the card's figures, with the report's changes: no chart title and no line under a map's colour scale
(the captions say both). Downloads about 17 GB once (``data/``, ``labels/lfm25/decisions.parquet``,
``polygons/shapes/``, ``benchmarks/``) into a temporary folder. Download and counts take about 3 minutes and
6 GB of memory on 4 cores.

Run:  uv run --project ../../packages/corpus python corpus.py [OUTPUT_DIR]   (default: this folder)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import polars as pl
from pampa_common import worldmap
from pampa_corpus import hub
from pampa_corpus.label import attach
from pampa_corpus.publish import card, figures, pareto, report, stats
from pampa_corpus.translation_benchmark import card as translation_card
from pampa_corpus.translation_benchmark import config as translation_config
from pampa_corpus.translation_benchmark import results as translation_results
from style import DEJAVU, style

REPO = "NoeFlandre/PAMPA-Corpus"
# The report cites v5.3. It changes the country and continent columns, and no figure here reads them.
REVISION = hub.Revision("2b84dee42278cc951a083423b65cac8389f9cd71")  # tag v5.2
TRANSLATION_SCORES = "benchmarks/translation/scores"
# Its path at v5.2. Later releases hold it in benchmarks/relevance/runs.parquet (#524).
RELEVANCE_RESULTS = "benchmarks/relevance/reports/aggregates.csv"
FILES = [
    "data/*",
    f"{attach.folder(attach.CURRENT)}/decisions.parquet",
    "polygons/shapes/*",
    RELEVANCE_RESULTS,
    f"{TRANSLATION_SCORES}/*",
]


def landuse(release: Path, data: pl.LazyFrame) -> pl.LazyFrame:
    """The rows LFM2.5 labels as describing land use (``landuse`` of ``attach.corpus``).

    A semi join on the ids it said yes to: joining every decision to every row, as ``attach.corpus`` does,
    holds about 100 million ids in memory at once.
    """
    decisions = pl.scan_parquet(release / attach.folder(attach.CURRENT) / "decisions.parquet")
    said_yes = decisions.filter(pl.col("decision") == "yes").select("id")
    return data.join(said_yes, on="id", how="semi")


def maps(data: pl.LazyFrame, relevant: pl.LazyFrame, out: Path) -> None:
    """Sentences per cell, all of them and the land-use ones, with no label under the colour scale."""
    for name, rows in (("map_with_text_regardless_labels", data), ("map_landuse_LFM", relevant)):
        worldmap.counts_map(*report.cell_counts(stats.points(rows)), out / f"{name}.pdf", "")


def charts(data: pl.LazyFrame, polygons: pl.LazyFrame, out: Path) -> None:
    """The language and area charts, untitled."""
    top = stats.top_languages(data, card.TOP_LANGUAGES)
    figures.language_bars(top, out / "languages.pdf", titled=False)
    texts = stats.with_text(data, polygons)
    median = stats.polygon_areas(texts)["p50"].item()
    figures.area_histogram(stats.area_histogram(texts), median, out / "areas.pdf", titled=False)


def benchmarks(release: Path, out: Path) -> None:
    """The Pareto charts of the relevance and translation benchmarks, as on their cards."""
    points = pareto.points(pl.read_csv(release / RELEVANCE_RESULTS), pareto.read_models())
    figures.pareto_frontier(points, pareto.frontier(points), out / "pareto-frontier.pdf")
    scores = translation_results.read_scores(release / TRANSLATION_SCORES)
    models = translation_config.read_models()
    common = translation_results.common(scores)
    translation_card.pareto(translation_results.points(common, models), out / "translation_pareto.pdf")


def draw(release: Path, out: Path) -> None:
    """Every figure into ``out``, from the files downloaded in ``release``."""
    data = pl.scan_parquet(release / "data" / "*" / "*" / "*.parquet")
    with style(DEJAVU):
        maps(data, landuse(release, data), out)
        charts(data, pl.scan_parquet(release / "polygons" / "shapes" / "*.parquet"), out)
        benchmarks(release, out)


def main(out: Path) -> None:
    """Download the files once into a temporary folder, then draw every figure into ``out``."""
    with tempfile.TemporaryDirectory() as tmp:
        draw(hub.snapshot(REPO, REVISION, Path(tmp), FILES), out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
