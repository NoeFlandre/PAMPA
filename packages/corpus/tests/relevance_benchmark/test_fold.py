import hashlib
import json

import polars as pl
import pytest

from pampa_corpus.relevance_benchmark import fold

METRICS = {
    "accuracy": 0.86666,
    "balanced_accuracy": 0.56875,
    "confusion": {
        "false_negative": 1,
        "false_positive": 2,
        "true_negative": 3,
        "true_positive": 4,
        "unparsed": 0,
    },
    "f1": 0.8,
    "matthews_corrcoef": 0.5,
    "n_items": 10,
    "precision": 0.75,
    "recall": 0.9,
    "unparsed_rate": 0.0,
}

RUNTIME = """# Results

## Runtime performance

Some text.

| model_id | runtime | device | batch_size | sentences_per_second |
|---|---|---|---|---|
| org/a | transformers | Quadro RTX 6000 | 16 | 78.049 |
| org/b+DSpark | sglang |  | 16 | 1.444 |

## DSpark speculative decoding

| target_model | speedup |
|---|---|
| org/b | 2.18x |
"""


def _runs() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "path": ["en/org__a.json", "results/scorer-v1/predictions/en.json"],
            "run": ["org__a", "scorer-v1"],
            "language": ["en", "en"],
            "model_id": ["org/a", "org/scorer"],
            "metrics": [METRICS, METRICS],
            "metadata": ["{}", "{}"],
            "speed": [None, None],
        }
    )


def _leaderboard() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": ["org/a", "org/scorer"],
            "language": ["en", "en"],
            "accuracy": [0.8667, 0.8667],
            "balanced_accuracy": [0.5687, 0.5688],
            "truncated": [0, 1],
            "runtime": ["transformers", None],
            "accuracy_ci95": ["[0.8235, 0.9005]", "[0.1, 0.2]"],
            "mcnemar_p_vs_top": [1.0, 0.03],
        }
    )


def test_a_run_is_named_as_the_reports_name_it():
    names = fold.names(_runs())
    assert names.to_dicts() == [
        {"run": "org__a", "name": "org/a"},
        {"run": "scorer-v1", "name": "org/scorer"},
    ]


def test_the_leaderboard_joins_the_runs_without_its_rounded_metrics():
    runs = fold.runs(_runs(), _leaderboard())
    assert runs.columns == [*_runs().columns, "truncated", "runtime", "accuracy_ci95", "mcnemar_p_vs_top"]
    assert runs["accuracy_ci95"].to_list() == [[0.8235, 0.9005], [0.1, 0.2]]
    assert runs["truncated"].to_list() == [0, 1]


def test_a_leaderboard_row_without_its_run_is_refused():
    leaderboard = _leaderboard().with_columns(language=pl.lit("fr"))
    with pytest.raises(ValueError, match="no run for 2 leaderboard rows"):
        fold.runs(_runs(), leaderboard)


def test_the_runtime_table_is_read_from_the_methods_markdown():
    table = fold.runtime_table(RUNTIME)
    assert table.to_dicts() == [
        {
            "model_id": "org/a",
            "runtime": "transformers",
            "device": "Quadro RTX 6000",
            "batch_size": 16,
            "sentences_per_second": 78.049,
        },
        {
            "model_id": "org/b+DSpark",
            "runtime": "sglang",
            "device": None,
            "batch_size": 16,
            "sentences_per_second": 1.444,
        },
    ]


def test_a_runtime_table_may_end_the_markdown():
    markdown = "## Runtime performance\n\n| model_id | batch_size |\n|---|---|\n| org/a | 16 |"
    assert fold.runtime_table(markdown).to_dicts() == [{"model_id": "org/a", "batch_size": 16}]


def test_one_results_row_per_run_holds_the_aggregates_the_runtime_and_the_best_thresholds():
    aggregates = pl.DataFrame(
        {"model_id": ["org/a", "org/scorer"], "language_count": [85, 85], "f1_macro": [0.8, 0.7]}
    )
    runtime = pl.DataFrame(
        {"model_id": ["org/scorer", "org/a"], "language_count": [85, 85], "device": [None, "A100"]}
    )
    scoring = pl.DataFrame({"model_id": ["org/scorer"], "language_count": [85], "best_f1": [0.73]})
    results = fold.results(aggregates, runtime, scoring, fold.names(_runs()))
    assert results.to_dicts() == [
        {
            "run": "org__a",
            "model_id": "org/a",
            "language_count": 85,
            "f1_macro": 0.8,
            "device": "A100",
            "best_f1": None,
        },
        {
            "run": "scorer-v1",
            "model_id": "org/scorer",
            "language_count": 85,
            "f1_macro": 0.7,
            "device": None,
            "best_f1": 0.73,
        },
    ]


def test_a_results_row_without_its_run_is_refused():
    aggregates = pl.DataFrame({"model_id": ["org/a", "org/gone"]})
    with pytest.raises(ValueError, match="org/gone"):
        fold.results(aggregates, aggregates, aggregates, fold.names(_runs()))


def _old(folder):
    reports = folder / "reports"
    (reports / "scorer-v1").mkdir(parents=True)
    (reports / "d1").mkdir()
    for name in ("items", "predictions"):
        pl.DataFrame({"item_id": ["x"]}).write_parquet(folder / f"{name}.parquet")
    _runs().write_parquet(folder / "runs.parquet")
    _leaderboard().write_csv(reports / "leaderboard.csv")
    aggregates = pl.DataFrame(
        {"model_id": ["org/a", "org/scorer"], "language_count": [85, 85], "f1_macro": [0.8, 0.7]}
    )
    aggregates.write_csv(reports / "aggregates.csv")
    aggregates.filter(pl.col("model_id") == "org/scorer").write_csv(reports / "scorer-v1" / "aggregates.csv")
    pl.DataFrame({"model_id": ["org/scorer"], "language_count": [85], "best_f1": [0.73]}).write_csv(
        reports / "scoring_summary.csv"
    )
    pl.DataFrame({"model_id": ["org/scorer"], "threshold": [0.5], "f1_macro": [0.7]}).write_csv(
        reports / "threshold_sweep.csv"
    )
    (reports / "results-and-methodology.md").write_text(RUNTIME.replace("org/b+DSpark", "org/scorer"))
    (reports / "SNAPSHOT_STATUS.md").write_text("- Predictions per run: 300\n")
    (reports / "pareto-frontier.png").write_bytes(b"pareto")
    (reports / "v3-world-distribution.png").write_bytes(b"map")
    (reports / "scorer-v1" / "run-manifest.json").write_text('{"run_id": "scorer-v1"}')
    (reports / "scorer-v1" / "token-length-audit.csv").write_text("item_id,tokens\nx,29\n")
    digest = hashlib.sha256(b"item_id,tokens\nx,29\n").hexdigest()
    (reports / "scorer-v1" / "token-length-audit.json").write_text(f'{{"csv_sha256": "{digest}"}}')
    (reports / "d1" / "run-manifest.json").write_text('{"run_id": "d1"}')
    (reports / "d1" / "tie-audit.json").write_text('{"ties": 861}')
    return folder


AUDITS = {
    "scorer.json": {
        "run_manifest": "scorer-v1/run-manifest.json",
        "token_length_audit": "scorer-v1/token-length-audit.json",
    },
    "d1.json": {"run_manifest": "d1/run-manifest.json", "tie_audit": "d1/tie-audit.json"},
}


def test_the_fold_writes_the_kept_files_and_loses_no_value(tmp_path):
    old, new = _old(tmp_path / "old"), tmp_path / "new"
    written = fold.fold(old, new, AUDITS)
    assert sorted(p.relative_to(new).as_posix() for p in written) == [
        "audits/d1.json",
        "audits/scorer.json",
        "items.parquet",
        "plots/items-map.png",
        "plots/pareto.png",
        "predictions.parquet",
        "results.csv",
        "runs.parquet",
        "thresholds.csv",
    ]
    assert json.loads((new / "audits" / "d1.json").read_text()) == {
        "run_manifest": {"run_id": "d1"},
        "tie_audit": {"ties": 861},
    }
    assert (new / "plots" / "pareto.png").read_bytes() == b"pareto"
    assert pl.read_csv(new / "results.csv")["device"].to_list() == ["Quadro RTX 6000", None]
    (new / "README.md").write_text("Predictions per run: 300. Some text. 2.18\n")
    assert fold.lost(old, new, AUDITS) == []


def test_a_changed_or_missing_value_is_reported(tmp_path):
    old, new = _old(tmp_path / "old"), tmp_path / "new"
    fold.fold(old, new, AUDITS)
    (new / "README.md").write_text("nothing")
    pl.DataFrame({"item_id": ["y"]}).write_parquet(new / "items.parquet")
    pl.DataFrame({"model_id": ["org/scorer"], "threshold": [0.6], "f1_macro": [0.7]}).write_csv(
        new / "thresholds.csv"
    )
    runs = pl.read_parquet(new / "runs.parquet").with_columns(truncated=pl.lit(9))
    runs.write_parquet(new / "runs.parquet")
    json_path = new / "audits" / "d1.json"
    json_path.write_text(json_path.read_text().replace("861", "862"))
    (old / "reports" / "scorer-v1" / "aggregates.csv").write_text(
        "model_id,language_count,f1_macro\norg/scorer,85,0.9\n"
    )
    problems = fold.lost(old, new, AUDITS)
    assert problems[:6] == [
        "items.parquet changed",
        "leaderboard.csv: truncated differs",
        "threshold_sweep.csv differs",
        "d1/tie-audit.json differs",
        "scorer-v1/aggregates.csv: 1 rows not in aggregates.csv",
        "results-and-methodology.md: 2.18 not kept",
    ]
    assert "SNAPSHOT_STATUS.md: 300 not kept" in problems


def test_a_dropped_file_whose_hash_no_kept_file_records_is_reported(tmp_path):
    old, new = _old(tmp_path / "old"), tmp_path / "new"
    fold.fold(old, new, AUDITS)
    (new / "README.md").write_text("Predictions per run: 300. Some text. 2.18\n")
    (old / "reports" / "scorer-v1" / "token-length-audit.csv").write_text("item_id,tokens\nx,30\n")
    assert fold.lost(old, new, AUDITS) == ["scorer-v1/token-length-audit.csv: its SHA-256 is in no kept file"]
