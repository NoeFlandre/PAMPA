"""The description of the tables is what the code writes and what the docs show."""

from pathlib import Path

import polars as pl
import pytest
from pampa_common.tables import Dataset, page

from pampa_corpus.build import assemble
from pampa_corpus.contracts import problems
from pampa_corpus.label.parse import Answer, Decision, Failure
from pampa_corpus.tables import CONTINENTS, DATASET, LICENSES, _map_labels
from pampa_corpus.translate.assemble import NEW_COLUMNS

TABLES = {table.config: table for table in DATASET.tables}
COLUMNS = {config: {column.name: column for column in table.columns} for config, table in TABLES.items()}


def test_the_docs_page_is_up_to_date():
    """After a change of tables.py: `make tables`."""
    written = (Path(__file__).parents[1] / "docs" / "tables.md").read_text(encoding="utf-8")
    assert written == page(DATASET)


def test_the_polygons_are_written_with_the_described_columns():
    assert list(COLUMNS["shapes"]) == assemble.POLYGON_COLUMNS


def test_the_sentences_are_written_with_the_described_place_and_translation():
    assert set(COLUMNS["sentences"]) >= {*assemble.META_COLUMNS, *NEW_COLUMNS}


@pytest.mark.parametrize(
    ("column", "values"), [("decision", Decision), ("failure", Failure), ("answer", Answer)]
)
def test_the_labels_can_take_the_values_that_the_parser_gives(column, values):
    assert COLUMNS["labels_lfm25"][column].values == tuple(value.value for value in values)


def test_the_licences_are_those_of_the_sources():
    assert set(COLUMNS["sentences"]["license"].values) == set(LICENSES.values())


LABELS: dict[str, list[str | None]] = {
    "id": ["a", "b"],
    "text_sha256": ["1", "2"],
    "decision": ["yes", "failed"],
    "failure": [None, "truncated"],
    "answer": ["reasoned", None],
}


def _written(folder: Path, frame: dict[str, list[str | None]]) -> Path:
    folder.mkdir(parents=True)
    pl.DataFrame(frame).write_parquet(folder / "decisions.parquet")
    return folder


def test_a_described_table_that_keeps_its_values_has_no_problem(tmp_path):
    _written(tmp_path / "labels" / "lfm25", LABELS)
    assert problems(tmp_path) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"decision": ["yes", "maybe"]}, "decision: 1 not in failed, no, yes"),
        ({"decision": ["yes", None]}, "decision: 1 null"),
        ({"answer": ["guessed", None]}, "answer: 1 not in direct, reasoned"),
        ({"text_sha256": [None, None]}, "text_sha256: 2 null"),
    ],
)
def test_a_value_outside_the_description_stops_the_release(tmp_path, change, problem):
    _written(tmp_path / "labels" / "lfm25", LABELS | change)
    assert problems(tmp_path) == [f"labels/lfm25: {problem}"]


def test_each_item_of_a_list_is_checked(tmp_path):
    row = {
        **dict.fromkeys(COLUMNS["sentences"], "x"),
        "id": "a",
        "source": "website",
        "license": "other",
        "continent": CONTINENTS[0],
        "lat": 1.0,
        "lon": 1.0,
        "area_m2": 1.0,
        "polygon_ids": ["way/1"],
        "translation": "nllb",
        "label_lfm25": "yes",
        "label_gemma4": "failed",
        "text_issue": "gambling",
    }
    flags = [["truncated", "odd"], [], None]
    rows = [row | {"id": str(i), "translation_flags": flag} for i, flag in enumerate(flags)]
    pl.DataFrame(rows).write_parquet(tmp_path / "train-00000-of-00001.parquet")
    [found] = problems(tmp_path)
    assert found.startswith(".: translation_flags: 1 not in direction_changed, ")


@pytest.mark.parametrize(("prefix", "name"), [("eunis", "EUNIS"), ("worldcover", "ESA WorldCover")])
def test_the_labels_of_a_land_map_are_described_as_the_docs_show_them(prefix, name):
    table = _map_labels(prefix, name)
    docs = (Path(__file__).parents[1] / "docs" / "tables.md").read_text(encoding="utf-8")
    assert page(Dataset(DATASET.repo, (table,))).split("\n## ")[1].strip() in docs
    assert table.files == (f"polygons/{prefix}/*.parquet",)
