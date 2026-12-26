"""The description of the tables is what the code writes and what the docs show."""

from pathlib import Path

import polars as pl
from pampa_common.card_check import types
from pampa_common.tables import page

from pampa_assessment import configs, results
from pampa_assessment.pipeline import RESULT_SCHEMA
from pampa_assessment.tables import ANSWER_FIELDS, DATASET

TABLES = {table.config: table for table in DATASET.tables}


def test_the_docs_page_is_up_to_date() -> None:
    """After a change of tables.py: `make tables`."""
    written = (Path(__file__).parents[1] / "docs" / "tables.md").read_text(encoding="utf-8")
    assert written == page(DATASET)


def test_the_answers_are_written_with_the_described_columns_and_types() -> None:
    tags = dict.fromkeys(configs.TAGS, pl.String())
    assert TABLES["llm_predictions"].differences(types({**tags, **pl.Schema(RESULT_SCHEMA)}.items())) == []


def test_the_card_names_every_column_of_the_answers() -> None:
    assert {column.name for field in ANSWER_FIELDS for column in field.columns} == set(RESULT_SCHEMA)


def test_the_results_are_written_with_the_described_columns() -> None:
    assert [column.name for column in TABLES["results"].columns] == list(results.COLUMNS)


def test_every_config_of_the_card_is_described() -> None:
    assert list(TABLES) == [configs.RESULTS_CONFIG, *configs.CONFIGS]
