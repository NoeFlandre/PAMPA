from pathlib import Path

import polars as pl
import pytest

from pampa_common import contracts
from pampa_common.contracts import ContractError, applied, broken, not_null, one_row_per, within

NAN = float("nan")


def _table(path: Path, **columns: list[object]) -> Path:
    pl.DataFrame(columns).write_parquet(path)
    return path


def test_a_rule_counts_the_rows_that_break_it(tmp_path):
    table = _table(
        tmp_path / "t.parquet", id=["a", None, None], share=[0.0, 1.0, 1.01], lat=[-90.0, NAN, 90.5]
    )
    counts = applied(
        (*not_null("id"), *within(0, 1, "share"), *within(-90, 90, "lat")), ["id", "share", "lat"]
    )
    assert broken(table, counts) == ["id: 2 null", "share: 1 outside [0, 1]", "lat: 2 outside [-90, 90]"]


def test_a_value_below_the_range_is_outside_and_a_missing_one_is_not(tmp_path):
    table = _table(tmp_path / "t.parquet", share=[-0.01, None, 0.5])
    assert broken(table, applied(within(0, 1, "share"), ["share"])) == ["share: 1 outside [0, 1]"]


def test_a_rule_applies_only_to_a_table_that_has_its_column():
    assert list(applied(not_null("id", "text"), ["text", "free"])) == ["text: {} null"]


def test_the_rows_of_a_table_are_one_per_key(tmp_path):
    table = _table(tmp_path / "t.parquet", id=["a", "a", "a"], k=[1, 1, 5])
    assert broken(table, one_row_per("id", "k")) == ["id, k: 1 repeated"]
    assert broken(table, one_row_per("id")) == ["id: 2 repeated"]


def test_the_files_of_one_table_are_counted_together(tmp_path):
    files = [_table(tmp_path / f"{i}.parquet", id=["a", None]) for i in range(2)]
    assert broken(files, applied(not_null("id"), ["id"])) == ["id: 2 null"]


def test_a_table_that_keeps_its_rules_or_has_none_has_no_problem(tmp_path):
    table = _table(tmp_path / "t.parquet", id=["a"])
    assert broken(table, applied(not_null("id"), ["id"])) == []
    assert broken(table, {}) == []


def test_coordinates_are_on_the_globe(tmp_path):
    table = _table(tmp_path / "t.parquet", lat=[90.0, -90.5], lon=[180.5, -180.0])
    counts = applied(contracts.COORDINATES, ["lat", "lon"])
    assert broken(table, counts) == ["lat: 1 outside [-90, 90]", "lon: 1 outside [-180, 180]"]


def test_refuse_raises_every_problem_and_nothing_without_one():
    contracts.refuse([])
    with pytest.raises(ContractError) as error:
        contracts.refuse(problem for problem in ("a: id: 1 null", "b: k: 2 repeated"))
    assert str(error.value) == (
        "the tables break their data contracts, nothing was sent:\na: id: 1 null\nb: k: 2 repeated"
    )
