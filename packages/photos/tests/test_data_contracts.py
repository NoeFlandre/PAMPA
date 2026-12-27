from pathlib import Path
from typing import Any

import polars as pl
import pytest
from pampa_common.contracts import ContractError

from pampa_photos import contracts

PHOTOS = {
    "platform": ["flickr", "mapillary"],
    "photo_id": ["1", "1"],  # the same id on two platforms is two photos
    "status": ["ok", "ok"],
    "lat": [48.85, -12.5],
    "lon": [2.35, 179.9],
    "license": ["CC BY 4.0", "CC BY-SA 4.0"],
    "score_landscape": [0.0, 1.0],
}


def _table(path: Path, columns: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(columns).write_parquet(path)
    return path


def test_valid_tables_have_no_problem(tmp_path):
    shard = _table(tmp_path / "shard-00000.parquet", PHOTOS)
    embeddings = _table(tmp_path / "embeddings.parquet", {"photo_id": ["1", "2"], "vector": [[0.1], [0.2]]})
    assert contracts.problems(shard) == contracts.problems(embeddings) == []
    contracts.enforce([shard, embeddings, tmp_path / "README.md"])  # does not raise; a card is skipped


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"platform": [None, "flickr"]}, "platform: 1 null"),
        ({"photo_id": ["1", None]}, "photo_id: 1 null"),
        ({"license": [None, "CC0"]}, "license: 1 null"),
        ({"lat": [90.5, -90.0]}, "lat: 1 outside [-90, 90]"),
        ({"lat": [90.0, -90.5]}, "lat: 1 outside [-90, 90]"),
        ({"lat": [float("nan"), 0.0]}, "lat: 1 outside [-90, 90]"),
        ({"lat": [None, 0.0]}, "lat: 1 outside [-90, 90]"),  # a stored photo has its coordinates
        ({"lon": [180.5, -180.0]}, "lon: 1 outside [-180, 180]"),
        ({"lon": [180.0, -180.5]}, "lon: 1 outside [-180, 180]"),
        ({"score_landscape": [-0.01, 0.5]}, "score_landscape: 1 outside [0, 1]"),
        ({"score_landscape": [0.5, 1.01]}, "score_landscape: 1 outside [0, 1]"),
        ({"platform": ["flickr", "flickr"]}, "platform, photo_id: 1 repeated"),
    ],
)
def test_a_broken_table_is_reported(tmp_path, changes, problem):
    assert contracts.problems(_table(tmp_path / "t.parquet", PHOTOS | changes)) == [problem]


def test_only_stored_photos_must_be_on_the_globe(tmp_path):
    # The index keeps every attempt with the coordinates its source gave, as the 25 iNaturalist photos
    # whose latitude and longitude are swapped there; they were never stored.
    index = _table(
        tmp_path / "part-00000.parquet", PHOTOS | {"lat": [114.4, 0.0], "status": ["not_attempted", "ok"]}
    )
    assert contracts.problems(index) == []


@pytest.mark.parametrize(
    ("columns", "problem"),
    [
        pytest.param({"lat": [91.0], "lon": [0.0]}, "lat: 1 outside [-90, 90]", id="no-status-to-excuse-it"),
        pytest.param({"photo_id": ["1", "1"]}, "photo_id: 1 repeated", id="one-platform-without-its-name"),
    ],
)
def test_a_table_with_few_columns_still_has_its_rules(tmp_path, columns, problem):
    assert contracts.problems(_table(tmp_path / "t.parquet", columns)) == [problem]


def test_a_photo_has_one_row_for_each_of_its_polygons(tmp_path):
    links = {"platform": ["flickr"] * 2, "photo_id": ["1", "1"], "polygon_id": ["way/1", "way/2"]}
    assert contracts.problems(_table(tmp_path / "links.parquet", links)) == []
    twice = _table(tmp_path / "twice.parquet", links | {"polygon_id": ["way/1", "way/1"]})
    assert contracts.problems(twice) == ["platform, photo_id, polygon_id: 1 repeated"]
    unnamed = _table(tmp_path / "unnamed.parquet", links | {"polygon_id": ["way/1", None]})
    assert contracts.problems(unnamed) == ["polygon_id: 1 null"]


def test_columns_without_a_rule_are_free(tmp_path):
    assert contracts.problems(_table(tmp_path / "t.parquet", {"caption": [None]})) == []


def test_enforce_raises_every_problem_of_every_table(tmp_path):
    first = _table(tmp_path / "a.parquet", PHOTOS | {"license": [None, None]})
    second = _table(tmp_path / "b.parquet", {"photo_id": ["1", "1"]})
    with pytest.raises(ContractError) as error:
        contracts.enforce([first, second])
    assert str(error.value) == (
        "the tables break their data contracts, nothing was sent:\n"
        f"{first}: license: 2 null\n{second}: photo_id: 1 repeated"
    )


IMAGE = {"bytes": b"\xff\xd8", "path": None}
CLOSED = {
    "platform": ["flickr", "flickr", "flickr"],
    "photo_id": ["1", "2", "3"],
    "license": ["All Rights Reserved", "All Rights Reserved", "CC BY 2.0"],
}


def test_a_shared_table_holds_no_image_whose_license_forbids_sharing_it(tmp_path):
    table = _table(tmp_path / "t.parquet", CLOSED | {"image": [IMAGE, None, IMAGE]})
    assert contracts.problems(table) == ["image: 1 of a license that does not allow sharing"]
    assert contracts.problems(table, shared=False) == []


def test_a_closed_photo_without_its_image_may_be_shared(tmp_path):
    table = _table(tmp_path / "t.parquet", CLOSED | {"image": [None, None, IMAGE]})
    assert contracts.problems(table) == []


def test_enforce_lets_the_private_repo_hold_closed_images(tmp_path):
    table = _table(tmp_path / "t.parquet", CLOSED | {"image": [IMAGE, IMAGE, IMAGE]})
    contracts.enforce([table], shared=False)
    with pytest.raises(ContractError, match="does not allow sharing"):
        contracts.enforce([table])
