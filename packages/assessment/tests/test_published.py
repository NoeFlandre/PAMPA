"""The published-pool commands' local steps."""

import json
from pathlib import Path

import polars as pl
import pytest

from pampa_assessment.cli import published
from pampa_assessment.cli.files import published_record, run_pool
from pampa_assessment.publish.record import RunRecord


@pytest.mark.parametrize(
    ("summary", "record"),
    [
        ({"landuse": "no"}, RunRecord(landuse="no", task="eunis", unit="sentence")),
        (
            {"landuse": "yes", "task": "worldcover", "unit": "photo"},
            RunRecord(landuse="yes", task="worldcover", unit="photo"),
        ),
    ],
)
def test_published_record_reads_the_summary_with_its_defaults(
    tmp_path: Path, summary: dict[str, str], record: RunRecord
) -> None:
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    assert published_record(tmp_path) == record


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
