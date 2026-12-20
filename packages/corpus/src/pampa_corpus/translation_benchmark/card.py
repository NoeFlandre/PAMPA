"""The benchmark's card (``README.md``) and its figure, from the score rows.

The card's text is ``assets/README.md``, a template whose ``{placeholders}`` are filled here: the tables, and
the numbers its text quotes.
"""

from pathlib import Path

import polars as pl

from pampa_corpus.publish import figures
from pampa_corpus.translation_benchmark import results
from pampa_corpus.translation_benchmark.config import ASSETS, NLLB, TESTSETS, read_languages

FIGURE = "plots/pareto.png"
TESTSET_NAMES = {
    "flores_plus_devtest": "FLORES+",
    "ntrex_128": "NTREX-128",
    "tatoeba_xen": "Tatoeba",
    "wmt22_xen": "WMT22",
    "wmt23_xen": "WMT23",
}


def _billions(parameters: int) -> str:
    return f"{parameters / 1e9:.1f}B"


def models_table(points: pl.DataFrame) -> str:
    """One row per model, best chrF++ first."""
    lines = [
        "| Model | Parameters | chrF++ ↑ | COMET-22 ↑ | MetricX-24 ↓ | Failures | Best in |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in points.sort("chrf_pp", descending=True).iter_rows(named=True):
        name = f"**{r['label']}**" if r["model"] == NLLB else r["label"]
        lines.append(
            f"| {name} | {_billions(r['parameters'])} | {r['chrf_pp']:.1f} | {r['comet22']:.3f} | "
            f"{r['metricx24']:.2f} | {r['failures']:.1%} | {r['best_languages']} |"
        )
    return "\n".join(lines)


def testsets_table(table: pl.DataFrame, points: pl.DataFrame) -> str:
    """chrF++ of each model on each test set, in the order of the models table."""
    order = points.sort("chrf_pp", descending=True).select("model", "label")
    rows = order.join(table, on="model", how="left", maintain_order="left")
    lines = [
        "| Model | " + " | ".join(TESTSET_NAMES[t] for t in TESTSETS) + " |",
        "|---|" + "---:|" * len(TESTSETS),
    ]
    for r in rows.iter_rows(named=True):
        name = f"**{r['label']}**" if r["model"] == NLLB else r["label"]
        lines.append(f"| {name} | " + " | ".join(f"{r[t]:.1f}" for t in TESTSETS) + " |")
    return "\n".join(lines)


def numbers(scores: pl.LazyFrame, rows: pl.LazyFrame, points: pl.DataFrame) -> dict[str, str]:
    """The numbers the card's text quotes."""
    counts = scores.group_by("model").len().collect()
    shared = rows.select(*results.KEY).unique().collect()
    nllb = points.filter(pl.col("model") == NLLB).row(0, named=True)
    best = points.sort("chrf_pp", descending=True).row(0, named=True)
    largest = points["parameters"].max()
    languages = read_languages()
    return {
        "all_languages": str(len(languages)),
        "neural": str(languages["neural"].sum()),
        "models": str(len(points)),
        "rows": f"{counts['len'].sum():,}",
        "segments": f"{len(shared):,}",
        "languages": str(shared["corpus_lang"].n_unique()),
        "nllb_chrf_rank": str(results.nllb_rank(points, "chrf_pp")),
        "nllb_comet_rank": str(results.nllb_rank(points, "comet22")),
        "nllb_metricx_rank": str(results.nllb_rank(points, "metricx24")),
        "nllb_gap": f"{best['chrf_pp'] - nllb['chrf_pp']:.1f}",
        "best_label": best["label"],
        "best_size": _billions(best["parameters"]),
        "nllb_best_languages": str(nllb["best_languages"]),
        "nllb_share": f"{nllb['parameters'] / largest:.0%}",
    }


def pareto(points: pl.DataFrame, path: Path) -> Path:
    """The figure of the card: each metric against model size, its frontier, and the corpus's model ringed."""
    frontiers = {m: results.frontier(points, m) for m in results.METRICS}
    chosen = points.with_columns(chosen=pl.col("model") == NLLB)
    return figures.translation_pareto(chosen, frontiers, results.METRICS, path)


def write(scores: pl.LazyFrame, models: pl.DataFrame, out: Path) -> Path:
    """Write ``out/README.md`` and ``out/plots/pareto.png``, and return the card's path."""
    rows = results.common(scores)
    points = results.points(rows, models)
    pareto(points, out / FIGURE)
    text = (
        ASSETS.joinpath("README.md")
        .read_text()
        .format(
            models_table=models_table(points),
            testsets_table=testsets_table(results.by_testset(rows), points),
            figure=FIGURE,
            **numbers(scores, rows, points),
        )
    )
    path = out / "README.md"
    path.write_text(text)
    return path
