"""The one description of a dataset's tables: what the checks, the cards and the docs read from it."""

import sys
from types import ModuleType

import pytest

from pampa_common import tables
from pampa_common.tables import Column, Dataset, Field, Table

ID = Field("The id", Column("id", "string", required=True))
PLACE = Field("Where", Column("lat", "float64", required=True), Column("lon", "float64"))
KIND = Field("`a` or `b`", Column("kind", "list[string]", values=("a", "b", "")))
SECRET = Field("Only for the docs", Column("run", "int32"), on_card=False)
ROWS = Table("rows", ("data/*/*.parquet",), "One row per thing", (ID, PLACE, KIND, SECRET))
CARD_TABLE = """| Field | Type | Description |
|---|---|---|
| `id` | string | The id |
| `lat`, `lon` | float | Where |
| `kind` | list[string] | `a` or `b` |"""
DATASET = Dataset("me/data", (ROWS,), (CARD_TABLE,))


def _module(monkeypatch, dataset: object = DATASET):
    module = ModuleType("described")
    vars(module)["DATASET"] = dataset
    monkeypatch.setitem(sys.modules, "described", module)


def test_a_card_table_has_one_line_per_field():
    assert tables.card_table((ID, PLACE, KIND), ("Column", "Meaning")) == (
        "| Column | Meaning |\n|---|---|\n"
        "| `id` | The id |\n| `lat`, `lon` | Where |\n| `kind` | `a` or `b` |"
    )


def test_a_card_table_with_types_leaves_the_size_of_the_numbers_out():
    assert tables.card_table((PLACE, KIND), tables.WITH_TYPE) == (
        "| Field | Type | Description |\n|---|---|---|\n"
        "| `lat`, `lon` | float | Where |\n| `kind` | list[string] | `a` or `b` |"
    )


def test_a_card_table_with_types_of_a_whole_table():
    assert tables.card_table(ROWS.fields, tables.WITH_TYPE) == CARD_TABLE


def test_a_card_table_leaves_out_the_fields_kept_off_the_card():
    assert "run" not in tables.card_table(ROWS.fields, ("Column", "Meaning"))


def test_a_card_table_writes_a_line_shared_by_two_tables_once():
    short = Field("A vector", Column("vector", "list[float16, 2]"))
    long = Field("A vector", Column("vector", "list[float16, 4]"))
    assert tables.card_table((short, ID, long), ("column", "meaning")).count("A vector") == 1


def test_a_typed_card_line_refuses_columns_of_two_types():
    mixed = Field("Both", Column("a", "string"), Column("b", "int64"))
    with pytest.raises(ValueError, match="`a`, `b` share a card line but have the types int, string"):
        tables.card_table((mixed,), tables.WITH_TYPE)


def test_a_table_refuses_a_column_described_twice():
    with pytest.raises(ValueError, match="rows describes id, lat, lon twice"):
        Table("rows", ("*.parquet",), "x", (ID, ID, PLACE, PLACE))


HELD = {"id": "string", "lat": "float64", "lon": "float64", "kind": "list[string]", "run": "int32"}


def test_a_file_that_holds_the_described_columns_has_no_problem():
    assert ROWS.differences(HELD) == []
    assert ROWS.differences(dict(reversed(HELD.items()))) == []  # the order is free


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"extra": "bool"}, "`extra` (bool) is not described"),
        ({"lat": "float32"}, "`lat` is float32, described as float64"),
    ],
)
def test_a_file_that_differs_from_the_description_is_reported(change, problem):
    assert ROWS.differences(HELD | change) == [problem]


def test_a_described_column_that_the_file_lacks_is_reported():
    assert ROWS.differences({name: kind for name, kind in HELD.items() if name != "run"}) == [
        "`run` (int32) is missing"
    ]


def test_a_table_is_found_by_its_columns():
    assert DATASET.holding(["more", *HELD]) is DATASET.holding(HELD) is ROWS
    assert DATASET.holding(["id", "lat"]) is None


PAGE = """\
# Tables

Every table that a config of [`me/data`](https://huggingface.co/datasets/me/data) loads, with all its columns.
This page is generated from the package's `tables.py`.

## `rows`

One row per thing. Files: `data/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `id` | string | no | The id | any |
| `lat` | float64 | no | Where | any |
| `lon` | float64 | yes | Where | any |
| `kind` | list[string] | yes | `a` or `b` | `a`, `b`, empty text |
| `run` | int32 | yes | Only for the docs | any |
"""


def test_the_docs_page_lists_every_column():
    assert tables.page(DATASET) == PAGE


def test_the_docs_page_drops_links_to_sections_of_the_card():
    linked = Field("See [Photos](#photos) or [x](https://x.org)", Column("id", "string"))
    table = Table("rows", ("a/*.parquet", "b/*.parquet"), "One row", (linked,))
    page = tables.page(Dataset("me/data", (table,)))
    assert "| See Photos or [x](https://x.org) |" in page
    assert "One row. Files: `a/*.parquet`, `b/*.parquet`." in page


def test_the_command_writes_the_page(monkeypatch, tmp_path):
    _module(monkeypatch)
    assert tables.main(["described", str(tmp_path / "tables.md")]) == 0
    assert (tmp_path / "tables.md").read_text(encoding="utf-8") == PAGE


def test_a_module_gives_its_dataset(monkeypatch):
    _module(monkeypatch)
    assert tables.load("described") is DATASET


def test_a_module_without_a_dataset_is_refused(monkeypatch):
    _module(monkeypatch, "not one")
    with pytest.raises(TypeError, match=r"described\.DATASET is not a Dataset"):
        tables.load("described")
