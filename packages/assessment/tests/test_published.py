"""The published-pool commands' local steps."""

import json
from pathlib import Path

import polars as pl
import pytest

from pampa_assessment.cli import published
from pampa_assessment.cli.files import published_record, run_pool
from pampa_assessment.publish.record import RunRecord


def test_published_record_reads_the_summary_with_its_defaults(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text('{"landuse": "no"}', encoding="utf-8")

    assert published_record(tmp_path) == RunRecord(landuse="no", task="eunis", unit="sentence")


def test_published_record_keeps_the_task_and_unit_the_summary_names(tmp_path: Path) -> None:
    summary = '{"landuse": "yes", "task": "worldcover", "unit": "photo"}'
    (tmp_path / "summary.json").write_text(summary, encoding="utf-8")

    assert published_record(tmp_path) == RunRecord(landuse="yes", task="worldcover", unit="photo")


def test_the_run_pool_is_the_pool_file_else_the_sample(tmp_path: Path) -> None:
    pl.DataFrame({"id": [1, 2], "text": ["a", "b"]}).write_parquet(tmp_path / "order.parquet")

    assert run_pool(tmp_path, ["id"]).to_dict(as_series=False) == {"id": [1, 2]}

    pl.DataFrame({"id": [3], "text": ["c"]}).write_parquet(tmp_path / "pool.parquet")

    assert run_pool(tmp_path).to_dict(as_series=False) == {"id": [3], "text": ["c"]}


@pytest.mark.parametrize("pool", ["eunis/sentences/yes/lfm25", "worldcover/photos/gemma4"])
def test_root_files_covers_the_places_of_sentence_and_photo_pools(tmp_path: Path, pool: str) -> None:
    answers = tmp_path / pool / "llm" / "predictions.parquet"
    answers.parent.mkdir(parents=True)
    pl.DataFrame({"lat": [-10.0, 40.0], "lon": [120.0, -3.5]}).write_parquet(answers)

    published._root_files(tmp_path, "v2.2")

    collection = json.loads((tmp_path / "stac" / "collection.json").read_text(encoding="utf-8"))
    assert collection["extent"]["spatial"]["bbox"] == [[-3.5, -10.0, 120.0, 40.0]]
