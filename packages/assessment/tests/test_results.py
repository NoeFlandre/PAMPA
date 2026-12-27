"""The headline results table: every pool's scores, by method, k and level."""

import json
from pathlib import Path

import polars as pl
from pampa_common import harrier

from pampa_assessment import settings
from pampa_assessment.publish.configs import TAGS
from pampa_assessment.publish.results import COLUMNS, results

POOL = "eunis/sentences/yes/lfm25"
SUMMARY = {
    "labelling_round": settings.DEFAULT_ROUND,
    "source_revision": "2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e",
    "model": settings.MODEL_ID,
    "model_revision": settings.MODEL_REVISION,
}
SCORES = {
    f"{prefix}{metric}{end}": 0.5
    for prefix in ("", "baseline_")
    for metric in ("micro_f1", "macro_f1")
    for end in ("", "_low", "_high")
}


def table(**columns: list[object]) -> pl.DataFrame:
    rows = len(next(iter(columns.values())))
    return pl.DataFrame({**columns, **{name: [value] * rows for name, value in SCORES.items()}}).with_columns(
        baseline=pl.lit("URBAN"), labels=pl.lit(3)
    )


def write_pool(root: Path) -> None:
    folder = root / POOL
    (folder / "knn").mkdir(parents=True)
    (folder / "knn_places").mkdir()
    (folder / "llm").mkdir()
    (folder / "summary.json").write_text(json.dumps(SUMMARY), encoding="utf-8")
    table(prefix=[10, 100], sentences=[10, 100], level=[1, 1], truncated=[0, 2]).write_parquet(
        folder / "llm" / "metrics.parquet"
    )
    table(k=[1, 5], sentences=[40, 40], level=[1, 1]).write_parquet(folder / "knn" / "metrics.parquet")
    table(k=[1, 1], sentences=[40, 3], level=[1, 1], bucket=["all", "1"]).write_parquet(
        folder / "knn_places" / "metrics.parquet"
    )


def test_results_stack_the_three_methods_of_each_pool_led_by_its_tags(tmp_path: Path) -> None:
    write_pool(tmp_path)

    rows = results(tmp_path, [POOL, "eunis/photos/gemma4"])

    assert rows.columns == list(COLUMNS)
    assert rows.columns[: len(TAGS)] == list(TAGS)
    assert rows.select("method", "k", "texts").rows() == [
        ("llm", None, 100),  # the largest sample only
        ("knn", 1, 40),
        ("knn", 5, 40),
        ("knn_places", 1, 40),  # every place size only
    ]
    assert rows["pool"].unique().to_list() == ["yes"]
    assert rows.select("method", "model").unique(maintain_order=True).rows() == [
        ("llm", settings.MODEL_ID),
        ("knn", harrier.MODEL),  # the neighbours answer by the embedding model
        ("knn_places", harrier.MODEL),
    ]


def test_results_of_no_pool_are_empty(tmp_path: Path) -> None:
    assert results(tmp_path, [POOL]).is_empty()
