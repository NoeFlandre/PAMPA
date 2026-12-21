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
| org/scorer | pipeline |  | 16 | 1.444 |

## DSpark speculative decoding

| target_model | speedup |
|---|---|
| org/b | 2.18x |
"""


def _metadata(model_id: str, runtime: str, language: str = "en") -> str:
    keys = {"model_id": model_id, "language": language, "run_id": "x", "inference": "generate"}
    return json.dumps(keys | {"runtime": runtime, "model_revision": "r1", "dtype": "bfloat16"})


def _runs() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "path": ["en/org__a.json", "fr/org__a.json", "results/scorer-v1/predictions/en.json"],
            "run": ["org__a", "org__a", "scorer-v1"],
            "language": ["en", "fr", "en"],
            "model_id": ["org/a", "org/a", "org/scorer"],
            "metrics": [METRICS, METRICS, METRICS],
            "metadata": [
                _metadata("org/a", "transformers"),
                _metadata("org/a", "transformers", "fr"),
                _metadata("org/scorer", "pipeline"),
            ],
            "speed": ['{"n_items": 10, "sentences_per_second": 78.0491}', None, None],
        }
    )


def _leaderboard() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": ["org/a", "org/a", "org/scorer"],
            "language": ["en", "fr", "en"],
            "accuracy": [0.8667, 0.8667, 0.8667],
            "truncated": [0, 0, 1],
            "sentences_per_second": [78.05, 70.0, 1.44],
            "accuracy_ci95": ["[0.8235, 0.9005]", "[0.8, 0.9]", "[0.1, 0.2]"],
            "mcnemar_p_vs_top": [1.0, 1.0, 0.03],
        }
    )


AGGREGATES = pl.DataFrame(
    {
        "model_id": ["org/a", "org/scorer"],
        "language_count": [2, 1],
        "n_items_total": [20, 10],
        "f1_macro": [0.8, 0.7],
    }
)
SCORING = pl.DataFrame({"model_id": ["org/scorer"], "language_count": [1], "best_f1": [0.73]})
SWEEP = pl.DataFrame(
    {
        "model_id": ["org/scorer", "org/scorer"],
        "language_count": [1, 1],
        "n_items_total": [10, 10],
        "threshold": [0.5, 0.6],
        "f1_macro": [0.7, 0.6],
    }
)


def _per_language() -> pl.DataFrame:
    return fold.per_language(_runs(), _leaderboard())


def test_a_run_is_named_as_the_reports_name_it():
    names = fold.names(_runs())
    assert names.to_dicts() == [
        {"run": "org__a", "name": "org/a"},
        {"run": "scorer-v1", "name": "org/scorer"},
    ]


def test_a_row_per_language_holds_the_json_keys_and_the_leaderboard_without_its_rounded_metrics():
    rows = _per_language()
    assert rows.columns[:4] == ["name", "run", "language", "model_id"]
    assert "path" not in rows.columns
    assert rows["accuracy"].to_list() == [0.86666] * 3  # the run's own metric, not the leaderboard's
    assert rows["runtime"].to_list() == ["transformers", "transformers", "pipeline"]
    assert rows["accuracy_ci95"].to_list() == [[0.8235, 0.9005], [0.8, 0.9], [0.1, 0.2]]
    assert rows["sentences_per_second"].to_list() == [78.0491, 70.0, 1.44]  # full where the JSON has it


def test_a_leaderboard_row_without_its_run_is_refused():
    leaderboard = _leaderboard().with_columns(language=pl.lit("de"))
    with pytest.raises(ValueError, match="no run for 3 leaderboard rows"):
        fold.per_language(_runs(), leaderboard)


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
            "model_id": "org/scorer",
            "runtime": "pipeline",
            "device": None,
            "batch_size": 16,
            "sentences_per_second": 1.444,
        },
    ]


def test_a_runtime_table_may_end_the_markdown():
    markdown = "## Runtime performance\n\n| model_id | batch_size |\n|---|---|\n| org/a | 16 |"
    assert fold.runtime_table(markdown).to_dicts() == [{"model_id": "org/a", "batch_size": 16}]


def test_one_row_per_run_holds_its_settings_aggregates_runtime_and_threshold_sweep():
    runs = fold.runs(_per_language(), AGGREGATES, fold.runtime_table(RUNTIME), SCORING, SWEEP)
    assert runs.columns == [
        "run",
        "model_id",
        "model_revision",
        "runtime",
        "language_count",
        "n_items_total",
        "f1_macro",
        "device",
        "batch_size",
        "sentences_per_second",
        "best_f1",
        "thresholds",
    ]
    assert runs["run"].to_list() == ["org/a", "org/scorer"]
    assert runs["best_f1"].to_list() == [None, 0.73]
    assert runs["thresholds"].to_list() == [
        None,
        [{"threshold": 0.5, "f1_macro": 0.7}, {"threshold": 0.6, "f1_macro": 0.6}],
    ]


def test_a_setting_that_varies_within_a_run_is_refused():
    rows = _per_language().with_columns(model_revision=pl.Series(["r1", "r2", "r1"]))
    with pytest.raises(ValueError, match="vary within a run: model_revision"):
        fold.runs(rows, AGGREGATES, AGGREGATES, AGGREGATES, SWEEP)


def test_an_aggregate_row_without_its_run_is_refused():
    aggregates = AGGREGATES.with_columns(model_id=pl.Series(["org/a", "org/gone"]))
    with pytest.raises(ValueError, match="no run named org/gone"):
        fold.runs(_per_language(), aggregates, AGGREGATES, AGGREGATES, SWEEP)


def test_the_scores_hold_what_varies_by_language():
    scores = fold.scores(_per_language())
    assert scores.columns[:3] == ["run", "language", "accuracy"]
    assert not {"model_id", "runtime", "model_revision", "run_id", "inference"} & set(scores.columns)
    assert scores["dtype"].to_list() == ["bfloat16"] * 3


def _old_predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "run": ["org__a", "scorer-v1"],
            "language": ["en", "en"],
            "item_id": ["x", "x"],
            "expected": ["yes", "yes"],
            "predicted": ["yes", "no"],
            "raw_output": ["yes", '{"yes": 0.2}'],
            "truncated": [False, False],
            "extra": ['{"generated_tokens": 3}', '{"label_scores": {"yes": 0.2, "no": 0.8}}'],
        }
    )


def test_a_prediction_keeps_its_extra_keys_as_columns_and_drops_the_expected_label():
    predictions = fold.predictions(_old_predictions(), fold.names(_runs()))
    assert predictions.to_dicts()[1] == {
        "run": "org/scorer",
        "language": "en",
        "item_id": "x",
        "predicted": "no",
        "raw_output": '{"yes": 0.2}',
        "truncated": False,
        "generated_tokens": None,
        "latency_seconds": None,
        "parse_mode": None,
        "accepted_drafts": None,
        "proposed_drafts": None,
        "verify_steps": None,
        "score_yes": 0.2,
        "score_no": 0.8,
    }
    assert predictions["generated_tokens"].to_list() == [3, None]


def _old(folder):
    reports = folder / "reports"
    (reports / "scorer-v1").mkdir(parents=True)
    pl.DataFrame({"item_id": ["x"], "language": ["en"], "label": ["yes"]}).write_parquet(
        folder / "items.parquet"
    )
    _old_predictions().write_parquet(folder / "predictions.parquet")
    _runs().write_parquet(folder / "runs.parquet")
    _leaderboard().write_csv(reports / "leaderboard.csv")
    AGGREGATES.write_csv(reports / "aggregates.csv")
    AGGREGATES.filter(pl.col("model_id") == "org/scorer").write_csv(reports / "scorer-v1" / "aggregates.csv")
    SCORING.write_csv(reports / "scoring_summary.csv")
    SWEEP.write_csv(reports / "threshold_sweep.csv")
    (reports / "results-and-methodology.md").write_text(RUNTIME)
    (reports / "SNAPSHOT_STATUS.md").write_text("- Predictions per run: 300\n")
    (reports / "pareto-frontier.png").write_bytes(b"pareto")
    (reports / "scorer-v1" / "run-manifest.json").write_text('{"run_id": "scorer-v1"}')
    return folder


def _folded(tmp_path):
    old, new = _old(tmp_path / "old"), tmp_path / "new"
    written = fold.fold(old, new)
    (new / "README.md").write_text("Predictions per run: 300. Some text. 2.18\n")
    return old, new, written


def test_the_fold_writes_four_tables_and_the_plot_and_loses_no_value(tmp_path):
    old, new, written = _folded(tmp_path)
    assert sorted(p.relative_to(new).as_posix() for p in written) == [
        "items.parquet",
        "plots/pareto.png",
        "predictions.parquet",
        "runs.parquet",
        "scores.parquet",
    ]
    assert (new / "plots" / "pareto.png").read_bytes() == b"pareto"
    assert pl.read_parquet(new / "runs.parquet")["device"].to_list() == ["Quadro RTX 6000", None]
    assert fold.lost(old, new) == []


def test_a_changed_or_missing_value_is_reported(tmp_path):
    old, new, _ = _folded(tmp_path)
    (new / "README.md").write_text("nothing")
    pl.DataFrame({"item_id": ["y"]}).write_parquet(new / "items.parquet")
    runs = pl.read_parquet(new / "runs.parquet")
    sweep = pl.lit([{"threshold": 0.5, "f1_macro": 0.1}]).cast(runs.schema["thresholds"])
    runs.with_columns(f1_macro=pl.lit(0.1), thresholds=sweep).write_parquet(new / "runs.parquet")
    scores = pl.read_parquet(new / "scores.parquet").drop("dtype")
    scores.with_columns(truncated=pl.lit(9), sentences_per_second=None).write_parquet(new / "scores.parquet")
    (old / "reports" / "scorer-v1" / "aggregates.csv").write_text(
        "model_id,language_count,n_items_total,f1_macro\norg/scorer,1,10,0.9\n"
    )
    assert fold.lost(old, new) == [
        "items.parquet changed",
        "runs.parquet: metadata.dtype not kept",
        "runs.parquet: speed.sentences_per_second differs",
        "leaderboard.csv: truncated differs",
        "leaderboard.csv: sentences_per_second differs",
        "aggregates.csv: f1_macro differs",
        "threshold_sweep.csv differs",
        "scorer-v1/aggregates.csv: 1 rows not in aggregates.csv",
        "results-and-methodology.md: 2.18 not kept",
        "SNAPSHOT_STATUS.md: 300 not kept",
    ]


def test_changed_predictions_are_reported(tmp_path):
    old, new, _ = _folded(tmp_path)
    predictions = pl.read_parquet(new / "predictions.parquet")
    predictions.with_columns(predicted=pl.lit("no")).write_parquet(new / "predictions.parquet")
    assert fold.lost(old, new) == ["predictions.parquet: predicted differs"]
    predictions.drop("parse_mode").write_parquet(new / "predictions.parquet")
    _old_predictions().with_columns(expected=pl.lit("no")).write_parquet(old / "predictions.parquet")
    assert fold.lost(old, new) == [
        "predictions.parquet: expected is not the item label",
        "predictions.parquet: columns differ",
    ]


def test_a_value_the_old_runs_table_held_must_stay(tmp_path):
    old, new, _ = _folded(tmp_path)
    scores = pl.read_parquet(new / "scores.parquet").with_columns(dtype=pl.lit("float32"))
    scores.write_parquet(new / "scores.parquet")
    assert fold.lost(old, new) == ["runs.parquet: metadata.dtype differs"]
