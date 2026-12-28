"""The description of the tables is what the code writes and what the docs show."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest
from pampa_common.card_check import types
from pampa_common.tables import page

from pampa_photos import contracts, layout, schema
from pampa_photos.caption import caption_embed, worker
from pampa_photos.curate import shape
from pampa_photos.embed import landscape_embeddings, landscape_score
from pampa_photos.fetch import index
from pampa_photos.tables import CARD_FIELDS, DATASET, PLATFORMS

if TYPE_CHECKING:
    import pyarrow as pa

TABLES = {table.config: table for table in DATASET.tables}


def test_the_docs_page_is_up_to_date() -> None:
    """After a change of tables.py: `make tables`."""
    written = (Path(__file__).parents[1] / "docs" / "tables.md").read_text(encoding="utf-8")
    assert written == page(DATASET)


# The files of one photo shard gain the name of that shard when they are packed (`packs`).
PACKED = {"shard": "string"}


@pytest.mark.parametrize(
    ("config", "written", "added"),
    [
        ("photos", schema.SCHEMA, {}),
        ("captions_gemma4", worker.SCHEMA, PACKED),
        ("caption_embeddings_gemma4", caption_embed.SCHEMA, PACKED),
        ("embeddings", landscape_embeddings.PACK_SCHEMA, {}),
        ("scores", landscape_score.SCHEMA, PACKED),
    ],
)
def test_each_table_is_written_with_the_described_columns_and_types(
    config: str, written: pa.Schema, added: dict[str, str]
) -> None:
    frame = pl.DataFrame(written.empty_table())
    assert TABLES[config].differences(types(frame.schema.items()) | added) == []


def test_the_flags_are_written_with_the_described_columns_and_types() -> None:
    assert TABLES["flags"].differences(types(shape.FLAGS_SCHEMA.items())) == []


def test_the_index_is_written_with_the_described_columns() -> None:
    assert {column.name for column in TABLES["index"].columns} == set(index.INDEX_COLUMNS)


def test_the_platforms_are_those_the_code_knows() -> None:
    assert sorted(PLATFORMS) == sorted(layout.ALL_SOURCES)


def test_the_columns_that_a_contract_refuses_empty_are_described_as_never_empty() -> None:
    required = {c.name for table in DATASET.tables for c in table.columns if c.required}
    assert set(contracts.NOT_NULL) <= required


def test_the_card_shows_every_field_of_the_tables_but_those_kept_off_it() -> None:
    shown = {field for table in DATASET.tables for field in table.fields if field.on_card}
    assert shown == set(CARD_FIELDS)
