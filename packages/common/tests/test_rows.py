from typing import TypedDict

import polars as pl
import pytest

from pampa_common.rows import rows


class Place(TypedDict):
    name: str


class Town(Place):
    people: int


def test_the_rows_of_a_table_are_typed():
    towns = rows(pl.DataFrame({"name": ["Montpellier"], "people": [300_000]}), Town)
    assert towns[0]["people"] == 300_000
    assert towns == [{"name": "Montpellier", "people": 300_000}]


def test_a_missing_column_is_refused_even_in_an_empty_table():
    with pytest.raises(
        ValueError, match=r"^a Town needs the columns that the table does not have: name, people$"
    ):
        rows(pl.DataFrame({"Name": []}), Town)
