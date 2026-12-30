from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest
from pampa_common.contracts import ContractError

from pampa_corpus import contracts

ROWS = {
    "id": ["a", "b"],
    "text": ["Un champ.", "A forest."],
    "lat": [45.0, -12.5],
    "lon": [3.0, 179.9],
    "license": ["ODbL-1.0", "CC-BY-SA-4.0"],
}


def _shard(folder: Path, name: str = "train-00000-of-00001.parquet", **changes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    pl.DataFrame(ROWS | changes).write_parquet(path)
    return path


def test_a_valid_release_has_no_problem(tmp_path):
    _shard(tmp_path / "data" / "wikipedia" / "fra_Latn")
    _shard(tmp_path / "polygons" / "shapes", polygon_id=["way/1", "way/2"])
    (tmp_path / "README.md").write_text("card")
    assert contracts.problems(tmp_path) == []
    contracts.enforce(tmp_path)  # does not raise


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"lat": [None, 1.0]}, "lat: 1 null"),
        ({"lon": [2.0, None]}, "lon: 1 null"),
        ({"id": ["a", None]}, "id: 1 null"),
        ({"text": [None, "x"]}, "text: 1 null"),
        ({"lat": [90.5, -90.0]}, "lat: 1 outside [-90, 90]"),
        ({"lat": [90.0, -90.5]}, "lat: 1 outside [-90, 90]"),
        ({"lon": [180.5, -180.0]}, "lon: 1 outside [-180, 180]"),
        ({"lon": [180.0, -180.5]}, "lon: 1 outside [-180, 180]"),
        ({"lat": [float("nan"), 0.0]}, "lat: 1 outside [-90, 90]"),
        ({"id": ["a", "a"]}, "id: 1 repeated"),
        ({"polygon_id": ["way/1", "way/1"]}, "polygon_id: 1 repeated"),
        ({"license": ["MIT", "CC-BY-SA-4.0"]}, "license: 1 not in CC-BY-SA-4.0, ODbL-1.0, other"),
        ({"license": [None, "other"]}, "license: 1 null"),
    ],
)
def test_a_broken_invariant_is_reported_with_its_folder(tmp_path, changes, problem):
    _shard(tmp_path / "data" / "website" / "eng_Latn", **changes)
    assert contracts.problems(tmp_path) == [f"data/website/eng_Latn: {problem}"]


@pytest.mark.parametrize(
    "columns",
    [
        pytest.param(
            {"polygon_id": ["way/1", "way/1"], "document_id": ["a", "b"]},
            id="a-polygon-repeated-in-a-table-of-links",
        ),
        pytest.param(
            {"polygon_id": ["way/1", "way/1"], "url": ["https://a.org", "https://b.org"]},
            id="a-polygon-with-two-addresses",
        ),
        pytest.param(
            {"text": [None, "Un pré."], "text_status": ["fetch_error", "success"]},
            id="a-missing-text-whose-table-says-why",
        ),
    ],
)
def test_what_a_table_may_hold(tmp_path, columns):
    _shard(tmp_path / "table", **columns)
    assert contracts.problems(tmp_path) == []


def test_a_table_of_articles_may_write_the_licence_as_wikipedia_does(tmp_path):
    written = ["CC BY-SA 4.0", "CC BY-SA 4.0"]
    _shard(tmp_path / "documents", document_id=["a", "b"], license=written)
    assert contracts.problems(tmp_path) == []
    _shard(tmp_path / "sentences", license=written)
    assert contracts.problems(tmp_path) == ["sentences: license: 2 not in CC-BY-SA-4.0, ODbL-1.0, other"]


OTHER_SCHEMA = "train-00001-of-00002.parquet has another schema than train-00000-of-00002.parquet"


@pytest.mark.parametrize(
    ("first", "second", "columns", "problem"),
    [
        pytest.param("00000-of-00002", "00001-of-00002", {"id": ["b", "c"]}, "id: 1 repeated", id="repeated"),
        pytest.param(
            "00000-of-00003",
            "00002-of-00003",
            {"id": ["c", "d"]},
            "shards 00000, 00002 of 00003; 00001 of 00003 missing",
            id="a-missing-shard",
        ),
        pytest.param(
            "00000-of-00001",
            "00001-of-00002",
            {"id": ["c", "d"]},
            "shards 00000 of 00001, 00001 of 00002; 00000 of 00002 missing",
            id="shards-of-two-writes",
        ),
        # The values of a shard with another schema are not read: the repeated ids are not reported.
        pytest.param(
            "00000-of-00002", "00001-of-00002", {"lat": ["north", "south"]}, OTHER_SCHEMA, id="another-type"
        ),
        pytest.param(
            "00000-of-00002",
            "00001-of-00002",
            {"id": ["c", "d"], "extra": [1, 2]},
            OTHER_SCHEMA,
            id="another-column",
        ),
    ],
)
def test_two_shards_that_do_not_go_together_are_reported(tmp_path, first, second, columns, problem):
    _shard(tmp_path / "unlabelled", f"train-{first}.parquet")
    _shard(tmp_path / "unlabelled", f"train-{second}.parquet", **columns)
    assert contracts.problems(tmp_path) == [f"unlabelled: {problem}"]


def test_folders_are_checked_on_their_own(tmp_path):
    _shard(tmp_path / "data" / "wikipedia" / "fra_Latn")
    _shard(tmp_path / "labels" / "round", "decisions.parquet")  # the same ids, in another table
    assert contracts.problems(tmp_path) == []


def test_columns_without_a_rule_are_free(tmp_path):
    folder = tmp_path / "assets"
    folder.mkdir()
    pl.DataFrame({"name": [None, None], "count": [1, 1]}).write_parquet(folder / "stats.parquet")
    assert contracts.problems(tmp_path) == []


def test_a_column_of_nulls_only_fits_any_type(tmp_path):
    # As in polygons/eunis: a shard of polygons without any EUNIS label has a column of type null.
    folder = tmp_path / "polygons" / "eunis"
    _shard(folder, "train-00000-of-00003.parquet", code=[[1], [2]])
    _shard(folder, "train-00001-of-00003.parquet", id=["c", "d"], code=[None, None])
    _shard(folder, "train-00002-of-00003.parquet", id=["e", "f"], code=[[3], None])
    assert contracts.problems(tmp_path) == []


def test_schema_metadata_is_not_part_of_the_schema(tmp_path):
    folder = tmp_path / "polygons" / "shapes"
    _shard(folder, "train-00000-of-00002.parquet", polygon_id=["way/1", "way/2"])
    table = pl.DataFrame(ROWS | {"polygon_id": ["way/3", "way/4"], "id": ["c", "d"]}).to_arrow()
    pq.write_table(table.replace_schema_metadata({b"geo": b"{}"}), folder / "train-00001-of-00002.parquet")
    assert contracts.problems(tmp_path) == []


def test_enforce_raises_every_problem(tmp_path):
    _shard(tmp_path / "unlabelled", lat=[None, 91.0], id=["a", "a"])
    with pytest.raises(ContractError) as error:
        contracts.enforce(tmp_path)
    assert str(error.value) == (
        "the tables break their data contracts, nothing was sent:\n"
        "unlabelled: lat: 1 null\nunlabelled: lat: 1 outside [-90, 90]\nunlabelled: id: 1 repeated"
    )


def test_a_folder_of_separate_files_can_be_checked_one_table_per_file(tmp_path):
    """The explorer's data holds one table per file, each with its own columns."""
    pl.DataFrame({"cell": ["a"], "n": [1]}).write_parquet(tmp_path / "cells.parquet")
    pl.DataFrame({"id": [1], "lat": [1.0], "lon": [2.0]}).write_parquet(tmp_path / "sentences.parquet")
    assert contracts.problems(tmp_path) == [".: sentences.parquet has another schema than cells.parquet"]
    assert contracts.problems(tmp_path, per_file=True) == []
    pl.DataFrame({"id": [1, 1], "lat": [1.0, 99.0], "lon": [2.0, 2.0]}).write_parquet(
        tmp_path / "sentences.parquet"
    )
    assert contracts.problems(tmp_path, per_file=True) == [
        "sentences.parquet: lat: 1 outside [-90, 90]",
        "sentences.parquet: id: 1 repeated",
    ]


def test_every_shard_is_compared_with_the_types_the_earlier_ones_settled(tmp_path):
    folder = tmp_path / "polygons" / "eunis"
    _shard(folder, "train-00000-of-00004.parquet", code=[None, None])  # any type yet
    _shard(folder, "train-00001-of-00004.parquet", id=["c", "d"], code=[[1], [2]])
    _shard(folder, "train-00002-of-00004.parquet", id=["e", "f"], code=["3", "4"])
    _shard(folder, "train-00003-of-00004.parquet", id=["g", "h"], code=[[5], None])
    assert contracts.problems(tmp_path) == [
        "polygons/eunis: train-00002-of-00004.parquet has another schema than train-00000-of-00004.parquet"
    ]
