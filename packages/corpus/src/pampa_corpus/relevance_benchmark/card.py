"""The benchmark's card (``README.md``), from its ``results.csv``.

The card's text is ``assets/README.md``, a template whose ``{placeholders}`` are filled here: the table of
every run, the table of each scoring model's best thresholds, and the row counts.
"""

from importlib.resources import files
from pathlib import Path

import polars as pl

ASSETS = files("pampa_corpus.relevance_benchmark").joinpath("assets")
LABELLER = "LiquidAI/LFM2.5-2.6B+DSpark-throughput-b16"  # the run whose settings label the corpus (ADR 0003)
METRICS = {
    "balanced_accuracy_macro": "Balanced accuracy",
    "f1_macro": "F1",
    "matthews_corrcoef_macro": "MCC",
    "precision_macro": "Precision",
    "recall_macro": "Recall",
}
BEST = {
    "best_mcc": "MCC",
    "best_f1": "F1",
    "best_balanced_accuracy": "Balanced accuracy",
    "best_precision": "Precision",
    "best_recall": "Recall",
}


def results_table(results: pl.DataFrame) -> str:
    """One row per run, highest balanced accuracy first, the corpus's labeller in bold."""
    lines = [
        "| Run | " + " | ".join(METRICS.values()) + " | Unparsed |",
        "|---|" + "---:|" * (len(METRICS) + 1),
    ]
    for r in results.sort("balanced_accuracy_macro", "model_id", descending=[True, False]).iter_rows(
        named=True
    ):
        name = f"**{r['model_id']}**" if r["model_id"] == LABELLER else r["model_id"]
        cells = [f"{r[c]:.4f}" for c in METRICS] + [f"{r['unparsed_rate_macro']:.1%}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def thresholds_table(results: pl.DataFrame) -> str:
    """Each scoring model's best metrics, each at its threshold, highest best MCC first."""
    lines = [
        "| Model | " + " | ".join(f"{label} @ threshold" for label in BEST.values()) + " | ROC-AUC |",
        "|---|" + "---:|" * (len(BEST) + 1),
    ]
    scoring = results.filter(pl.col("best_mcc").is_not_null()).sort(
        "best_mcc", "model_id", descending=[True, False]
    )
    for r in scoring.iter_rows(named=True):
        cells = [f"{r[c]:g} @ {r[f'{c}_threshold']:g}" for c in BEST] + [f"{r['roc_auc_macro']:g}"]
        lines.append(f"| {r['model_id']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write(folder: Path) -> Path:
    """Write ``folder/README.md`` from ``folder/results.csv`` and ``folder/thresholds.csv``."""
    results = pl.read_csv(folder / "results.csv", infer_schema_length=None)
    text = (
        ASSETS.joinpath("README.md")
        .read_text()
        .format(
            runs=results.height,
            sweep=f"{pl.scan_csv(folder / 'thresholds.csv').select(pl.len()).collect().item():,}",
            results_table=results_table(results),
            thresholds_table=thresholds_table(results),
        )
    )
    path = folder / "README.md"
    path.write_text(text)
    return path
