"""The language model scored on the nearest neighbours' test texts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from pampa_assessment.score.held_out import (
    LLM_HELD_OUT,
    held_out_scores,
    read_answers,
    read_held_out,
    write_held_out,
)
from support import make_results

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.legend import Legend


def test_the_model_is_scored_on_the_test_texts_alone(legend: Legend) -> None:
    rows = make_results(legend)
    knn = pl.DataFrame({"id": [rows["id"][0], rows["id"][0]], "k": [1, 5]})

    scores = held_out_scores(rows, knn, legend)

    level_one = scores.filter(pl.col("level") == 1).to_dicts()[0]
    assert level_one["sentences"] == 1
    assert level_one["micro_f1"] == 1.0
    assert level_one["baseline_micro_f1"] == 1.0


def test_the_scores_are_written_and_read_back(tmp_path: Path, legend: Legend) -> None:
    rows = make_results(legend)
    scores = held_out_scores(rows, rows.select("id").with_columns(k=pl.lit(1)), legend)

    assert write_held_out(tmp_path, scores) == tmp_path / LLM_HELD_OUT
    assert read_held_out(tmp_path) is not None
    assert read_held_out(tmp_path / "missing") is None


def test_answers_are_read_with_the_neighbours_when_there_are(tmp_path: Path) -> None:
    answers = pl.DataFrame({"id": ["a", "b"], "gold_identifiers": [["X"], ["Y"]], "predicted": [["X"], []]})
    answers.with_columns(text=pl.lit("t")).write_parquet(tmp_path / "p.parquet")

    model, knn = read_answers(tmp_path / "p.parquet", tmp_path / "knn.parquet")
    assert knn is None
    assert model.columns == ["id", "gold_identifiers", "predicted"]

    pl.concat([answers.with_columns(k=pl.lit(k)) for k in (1, 5)]).write_parquet(tmp_path / "knn.parquet")
    _, knn = read_answers(tmp_path / "p.parquet", tmp_path / "knn.parquet")
    assert knn is not None
    assert knn.height == 4
