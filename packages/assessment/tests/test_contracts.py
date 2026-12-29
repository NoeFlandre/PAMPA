from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pampa_common.contracts import ContractError

from pampa_assessment import contracts

ANSWERS = {
    "id": ["a", "b"],
    "position": [0, 1],
    "cell": ["841fb47ffffffff", "841f903ffffffff"],
    "lat": [48.85, -12.5],
    "lon": [2.35, 179.9],
}
METRICS = {
    "level": [1, 2],
    "micro_f1": [0.5, 1.0],
    "micro_f1_low": [0.4, 0.9],
    "micro_f1_high": [0.6, 1.0],
    "macro_f1": [0.01, 0.0],
    "macro_f1_low": [0.02, 0.0],  # a macro F1 may lie outside its bootstrap interval
    "macro_f1_high": [0.03, 0.0],
}


def _table(path: Path, columns: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(columns).write_parquet(path)
    return path


def test_valid_results_have_no_problem(tmp_path):
    answers = _table(tmp_path / "final" / "predictions.parquet", ANSWERS)
    metrics = _table(tmp_path / "final" / "metrics.parquet", METRICS)
    knn = _table(tmp_path / "knn" / "predictions.parquet", {"id": ["a", "a"], "k": [1, 5]})
    assert [contracts.problems(file) for file in (answers, metrics, knn)] == [[], [], []]
    contracts.enforce([tmp_path / "final", tmp_path / "knn"])  # does not raise


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"id": ["a", None]}, "id: 1 null"),
        ({"position": [None, 1]}, "position: 1 null"),
        ({"cell": [None, "x"]}, "cell: 1 null"),
        ({"lat": [None, 1.0]}, "lat: 1 null"),
        ({"lon": [1.0, None]}, "lon: 1 null"),
        ({"lat": [90.5, -90.0]}, "lat: 1 outside [-90, 90]"),
        ({"lat": [90.0, -90.5]}, "lat: 1 outside [-90, 90]"),
        ({"lat": [float("nan"), 0.0]}, "lat: 1 outside [-90, 90]"),
        ({"lon": [180.5, -180.0]}, "lon: 1 outside [-180, 180]"),
        ({"lon": [180.0, -180.5]}, "lon: 1 outside [-180, 180]"),
        ({"id": ["a", "a"]}, "id: 1 repeated"),
    ],
)
def test_a_broken_answer_is_reported(tmp_path, changes, problem):
    assert contracts.problems(_table(tmp_path / "predictions.parquet", ANSWERS | changes)) == [problem]


def test_an_answer_is_one_row_per_id_and_k(tmp_path):
    knn = _table(tmp_path / "predictions.parquet", {"id": ["a", "a", "b"], "k": [1, 1, 1]})
    assert contracts.problems(knn) == ["id, k: 1 repeated"]


@pytest.mark.parametrize("name", [*contracts.SHARES, *contracts.SCORES])
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_a_score_or_share_outside_0_and_1_is_reported(tmp_path, name, value):
    table = _table(tmp_path / "metrics.parquet", {name: [0.0, 1.0, value, None]})
    assert contracts.problems(table) == [f"{name}: 1 outside [0, 1]"]


@pytest.mark.parametrize("name", contracts.GAPS)
@pytest.mark.parametrize("value", [-1.01, 1.01])
def test_a_gap_outside_minus_1_and_1_is_reported(tmp_path, name, value):
    table = _table(tmp_path / "sources.parquet", {name: [-1.0, 1.0, value, None]})
    assert contracts.problems(table) == [f"{name}: 1 outside [-1, 1]"]


@pytest.mark.parametrize("name", [*contracts.SCORES, *contracts.GAPS])
def test_an_interval_whose_ends_cross_is_reported(tmp_path, name):
    table = _table(tmp_path / "metrics.parquet", {f"{name}_low": [0.2, 0.5], f"{name}_high": [0.2, 0.4]})
    assert contracts.problems(table) == [f"{name}_low: 1 above {name}_high"]


def test_columns_without_a_rule_are_free(tmp_path):
    assert contracts.problems(_table(tmp_path / "regions.parquet", {"parent": [None], "test": [None]})) == []


def test_enforce_raises_every_problem_of_every_file(tmp_path):
    first = _table(tmp_path / "final" / "predictions.parquet", ANSWERS | {"lat": [None, 91.0]})
    second = _table(tmp_path / "knn" / "metrics.parquet", {"f1": [2.0]})
    with pytest.raises(ContractError) as error:
        contracts.enforce([tmp_path / "final", tmp_path / "knn"])
    assert str(error.value) == (
        "the tables break their data contracts, nothing was sent:\n"
        f"{first}: lat: 1 null\n{first}: lat: 1 outside [-90, 90]\n{second}: f1: 1 outside [0, 1]"
    )
