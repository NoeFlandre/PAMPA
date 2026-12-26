import os
import re
from pathlib import Path

import polars as pl

from pampa_corpus.relevance_benchmark import card

SWEEP = pl.List(pl.Struct({"threshold": pl.Float64, "f1_macro": pl.Float64}))


def _folder(tmp_path):
    runs = pl.DataFrame(
        {
            "run": ["org/a", card.LABELLER, "org/scorer"],
            "balanced_accuracy_macro": [0.7, 0.77441, 0.6],
            "f1_macro": [0.8, 0.81, 0.6],
            "matthews_corrcoef_macro": [0.5, 0.56, 0.2],
            "precision_macro": [0.7, 0.75, 0.6],
            "recall_macro": [0.9, 0.88, 0.7],
            "unparsed_rate_macro": [0.0, 0.0242, 0.0],
            "roc_auc_macro": [None, None, 0.7051],
        }
        | {best: [None, None, 0.2897] for best in card.BEST}
        | {f"{best}_threshold": [None, None, 1e-05] for best in card.BEST}
        | {"thresholds": pl.Series([None, None, [{"threshold": 0.5, "f1_macro": 0.6}] * 1200], dtype=SWEEP)}
    )
    runs.write_parquet(tmp_path / "runs.parquet")
    return tmp_path


SNAPSHOT = Path(__file__).parents[1] / "data" / "relevance_card_snapshot.md"


def test_the_card_fills_every_placeholder_as_the_snapshot(tmp_path):
    """Every table and number of the card. Regenerate with ``UPDATE_SNAPSHOTS=1`` after reviewing a change."""
    path = card.write(_folder(tmp_path))
    assert path == tmp_path / "README.md"
    text = path.read_text()
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(text)
    assert text == SNAPSHOT.read_text()
    assert set(re.findall(r"\{[a-z_]+\}", text)) == {"{base}"}  # the example's f-strings
    assert "| `runs.parquet` | run | 3 |" in text
    assert "(`thresholds`, 1,200 rows)" in text
    assert 'pl.read_parquet(f"{base}/runs.parquet")' in text


def test_the_runs_are_ranked_by_balanced_accuracy_with_the_labeller_in_bold(tmp_path):
    table = card.results_table(pl.read_parquet(_folder(tmp_path) / "runs.parquet")).splitlines()
    assert table[:2] == [
        "| Run | Balanced accuracy | F1 | MCC | Precision | Recall | Unparsed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    assert table[2] == f"| **{card.LABELLER}** | 0.7744 | 0.8100 | 0.5600 | 0.7500 | 0.8800 | 2.4% |"
    assert table[3:] == [
        "| org/a | 0.7000 | 0.8000 | 0.5000 | 0.7000 | 0.9000 | 0.0% |",
        "| org/scorer | 0.6000 | 0.6000 | 0.2000 | 0.6000 | 0.7000 | 0.0% |",
    ]


def test_only_the_scoring_models_have_a_best_threshold(tmp_path):
    table = card.thresholds_table(pl.read_parquet(_folder(tmp_path) / "runs.parquet")).splitlines()
    best = " | ".join(
        f"{name} @ threshold" for name in ("MCC", "F1", "Balanced accuracy", "Precision", "Recall")
    )
    assert table[:2] == [f"| Model | {best} | ROC-AUC |", "|---|---:|---:|---:|---:|---:|---:|"]
    assert table[2:] == ["| org/scorer | " + " | ".join(["0.2897 @ 1e-05"] * 5) + " | 0.7051 |"]


def test_runs_go_from_the_best_down_and_ties_by_name(tmp_path):
    scorer = pl.read_parquet(_folder(tmp_path) / "runs.parquet").tail(1)
    runs = pl.concat(
        scorer.with_columns(run=pl.lit(run), balanced_accuracy_macro=pl.lit(score), best_mcc=pl.lit(score))
        for run, score in [("low", 0.1), ("tie-b", 0.5), ("a-worse", 0.4), ("tie-a", 0.5), ("top", 0.9)]
    )
    for table in (card.results_table(runs), card.thresholds_table(runs)):
        names = [line.split(" | ")[0].removeprefix("| ") for line in table.splitlines()[2:]]
        assert names == ["top", "tie-a", "tie-b", "a-worse", "low"]
