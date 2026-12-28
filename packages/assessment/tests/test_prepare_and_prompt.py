from pathlib import Path

import polars as pl
import pytest

from pampa_assessment.answer.prompt import (
    INSTRUCTIONS,
    PROMPT_VERSION,
    build_messages,
    candidate_block,
    candidates,
)
from pampa_assessment.legend import EunisClass, Legend
from pampa_assessment.prepare.corpus import (
    build_pool,
    compact_labels,
    legend_table_from_csv,
    select_part,
)


def test_build_pool_skips_polygons_without_eunis_label() -> None:
    sentences = pl.DataFrame(
        {
            "id": ["a", "b"],
            "text": ["t", "u"],
            "translation": ["original", "original"],
            "polygon_ids": [["way/1"], ["way/2"]],
            "region": ["r", "r"],
            "lat": [45.0, 45.0],
            "lon": [5.0, 5.0],
        },
    )
    labels = pl.DataFrame(
        {
            "polygon_id": ["way/1", "way/2"],
            "eunis_code": [[1101], None],
            "eunis_shares": [[1.0], None],
        },
        schema_overrides={"eunis_code": pl.List(pl.Int64)},
    )
    pool = build_pool(sentences, labels, pl.DataFrame({"id": ["a", "b"]}))
    assert pool["id"].to_list() == ["a"]
    assert pool["gold_codes"].to_list() == [[1101]]
    assert "cell" in pool.columns


def test_legend_table_from_csv_reads_hierarchy_columns(tmp_path: Path) -> None:
    csv = tmp_path / "legend.csv"
    csv.write_text(
        "Code,EUNIS1,EUNIS2,EUNIS3,EUNIS1_name,EUNIS2_name,EUNIS3_name\n"
        "1101,MA2,MA21,MA211,Littoral,Arctic,Saltmarsh\n",
        encoding="utf-8",
    )
    table = legend_table_from_csv(csv)
    assert table["EUNIS3"].to_list() == ["MA211"]
    assert table["Code"].to_list() == [1101]


def test_candidate_block_shows_the_path_and_describes_unnamed_classes(
    legend: Legend,
) -> None:
    assert candidate_block(legend).splitlines() == [
        "- URBAN: Built-up areas: towns, villages, industry, roads",
        "- MA211: Littoral > Arctic > Saltmarsh",
        "- MA22: Littoral > Atlantic",
    ]


def test_candidates_leave_out_nodata_and_fall_back_to_the_identifier() -> None:
    legend = Legend(
        [
            EunisClass(code=1, path=("X1",), name=None),
            EunisClass(code=2, path=("NODATA",), name=None),
        ]
    )
    assert [c.identifier for c in candidates(legend)] == ["X1"]
    assert candidate_block(legend) == "- X1: X1"


def test_build_messages_puts_instructions_and_sentence_in_order(legend: Legend) -> None:
    messages = build_messages("Salt marsh at the estuary.", legend)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == INSTRUCTIONS
    assert messages[1]["content"].endswith("Sentence:\nSalt marsh at the estuary.")
    assert "- MA211: Littoral > Arctic > Saltmarsh" in messages[1]["content"]
    assert PROMPT_VERSION == "zero-shot-v2"


def test_select_part_deals_sorted_files_round_robin() -> None:

    files = ["c.parquet", "a.parquet", "b.parquet", "d.parquet"]
    assert select_part(files, 0, 2) == ["a.parquet", "c.parquet"]
    assert select_part(files, 1, 2) == ["b.parquet", "d.parquet"]


def test_select_part_rejects_an_out_of_range_part() -> None:

    with pytest.raises(ValueError, match="part must satisfy"):
        select_part(["a.parquet"], 2, 2)


def test_compact_labels_keeps_labelled_rows_and_needed_columns() -> None:

    labels = pl.DataFrame(
        {
            "polygon_id": ["way/1", "way/2"],
            "osm_tag": ["x", "y"],
            "eunis_code": [[1101], None],
            "eunis_shares": [[1.0], None],
        },
        schema_overrides={"eunis_code": pl.List(pl.Int64)},
    )
    compact = compact_labels(labels)
    assert compact.columns == ["polygon_id", "eunis_code", "eunis_shares"]
    assert compact["polygon_id"].to_list() == ["way/1"]
