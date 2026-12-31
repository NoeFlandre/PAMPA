"""The description of the tables is what the code writes and what the docs show."""

from pathlib import Path

import polars as pl
from pampa_common.card_check import types
from pampa_common.tables import Column, page

from pampa_assessment.answer.pipeline import RESULT_SCHEMA
from pampa_assessment.publish import configs, results, sources
from pampa_assessment.score.sources import ALL, METHODS, SCHEMA, SOURCES
from pampa_assessment.tables import ANSWER_FIELDS, DATASET, _described, _gap, _scores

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


def test_the_scores_per_source_are_described_with_the_names_the_code_writes() -> None:
    columns = {column.name: column for column in TABLES["sources"].columns}
    assert set(columns) == {*sources.TAGS, *SCHEMA, "k", "training_texts"}
    assert columns["source"].values == (ALL, *SOURCES)
    assert columns["method"].values == METHODS
    assert {column.name: column.values for column in TABLES["text_sources"].columns}["source"] == SOURCES


def test_a_group_of_scores_has_both_f1_with_the_ends_of_their_intervals() -> None:
    micro, macro = _scores("baseline_", "the baseline")
    assert micro.meaning == "The micro F1 of the baseline (0 to 1), and its 95% bootstrap interval"
    assert micro.columns == (
        Column("baseline_micro_f1", "float64", required=True),
        Column("baseline_micro_f1_low", "float64", required=True),
        Column("baseline_micro_f1_high", "float64", required=True),
    )
    assert "macro F1" in macro.meaning
    assert macro.columns[0].name == "baseline_macro_f1"
    assert not micro.on_card
    assert not macro.on_card


def test_a_gap_to_wikipedia_may_be_empty_and_has_the_ends_of_its_interval() -> None:
    gap = _gap("macro")
    assert gap.meaning == (
        "The macro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. "
        "Null for Wikipedia, Wikivoyage and `all`"
    )
    assert gap.columns == (
        Column("macro_f1_gap", "float64"),
        Column("macro_f1_gap_low", "float64"),
        Column("macro_f1_gap_high", "float64"),
    )
    assert not gap.on_card


def test_a_column_for_the_docs_page_is_always_filled_and_stays_off_the_card() -> None:
    plain, listed = _described("id", "The id"), _described("n", "The rank", "int64", ("1", "2"))
    assert (plain.meaning, plain.columns) == ("The id", (Column("id", "string", required=True),))
    assert listed.columns == (Column("n", "int64", ("1", "2"), required=True),)
    assert not plain.on_card
