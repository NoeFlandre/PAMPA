"""Each stored photo with the Corpus polygons that hold its point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest
import shapely
from fakes import FakeHub

from pampa_photos import hub
from pampa_photos.curate import polygons

if TYPE_CHECKING:
    from pathlib import Path

PARK = shapely.box(5, 45, 5.1, 45.1)
POND = shapely.box(5.01, 45.01, 5.02, 45.02)
COUNTRY = shapely.box(0, 40, 10, 50)
RING = shapely.box(20, 45, 20.1, 45.1).difference(shapely.box(20.04, 45.04, 20.06, 45.06))


def _shapes(*rows: tuple[str, shapely.Geometry, float]) -> pl.DataFrame:
    """Rows of the Corpus' `polygons/shapes/`: the id of a polygon, its shape and its area."""
    return pl.DataFrame(
        {
            "polygon_id": [name for name, _, _ in rows],
            "area_m2": [area for _, _, area in rows],
            "geometry": [shapely.to_wkb(shape) for _, shape, _ in rows],
            "name": [None for _ in rows],
        },
        schema={"polygon_id": pl.String, "area_m2": pl.Float64, "geometry": pl.Binary, "name": pl.String},
    )


SHAPES = _shapes(
    ("way/1", PARK, 8.7e7), ("way/2", POND, 8.7e5), ("relation/3", COUNTRY, 8.7e11), ("relation/4", RING, 9e7)
)


def _index(*rows: tuple[str, str, float, float, str]) -> pl.DataFrame:
    """Rows of `index/`: platform, photo, latitude, longitude and status."""
    names = ["platform", "photo_id", "lat", "lon", "status"]
    table = pl.DataFrame(rows, schema=names, orient="row")
    return table.with_columns(shard=pl.format("{}/shard-00000.parquet", "platform"))


INDEX = _index(
    ("wikimedia", "w", 45.05, 5.05, "ok"),  # in the park
    ("flickr", "b", 45.015, 5.015, "ok"),  # in its pond
    ("flickr", "a", 45.05, 20.05, "ok"),  # in the hole of the ring
    ("flickr", "c", 45.05, 5.05, "http_404"),  # in the park, not stored
    ("mapillary", "m", 60.0, 60.0, "ok"),  # nowhere
)


def _write(path: Path, table: pl.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)
    return path


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[list[str], str]]:
    """Both datasets on the disk in the place of the Hub; returns what was asked of each."""
    _write(tmp_path / "photos/index/part-00000.parquet", INDEX)
    _write(tmp_path / "corpus/polygons/shapes/train-00000-of-00002.parquet", SHAPES.head(1))
    _write(tmp_path / "corpus/polygons/shapes/train-00001-of-00002.parquet", SHAPES.tail(3))
    asked = {}

    def download(patterns: list[str], _folder: Path, revision: str, repo: str = hub.REPO) -> Path:
        asked[repo] = (patterns, revision)
        return tmp_path / ("photos" if repo == hub.REPO else "corpus")

    monkeypatch.setattr(hub, "download_files", download)
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    return asked


def test_a_stored_photo_has_a_row_per_polygon_that_holds_it_the_smallest_first(tmp_path, local):
    found = polygons.compute(tmp_path)
    assert found.select("platform", "photo_id", "polygon_id", "area_m2").rows() == [
        ("flickr", "b", "way/2", 8.7e5),
        ("flickr", "b", "way/1", 8.7e7),
        ("wikimedia", "w", "way/1", 8.7e7),
    ]
    assert set(found["shard"]) == {"flickr/shard-00000.parquet", "wikimedia/shard-00000.parquet"}


def test_the_versions_read_are_the_pull_request_and_a_fixed_corpus(tmp_path, local, monkeypatch):
    monkeypatch.setenv("PHOTOS_PR", "refs/pr/7")
    polygons.compute(tmp_path)
    assert local == {
        hub.REPO: (["index/*"], "refs/pr/7"),
        polygons.CORPUS: (["polygons/shapes/*"], polygons.CORPUS_VERSION),
    }


def test_a_polygon_of_the_largest_area_is_kept_and_a_larger_one_is_not(tmp_path):
    limit = polygons.MAX_AREA_M2
    file = _write(tmp_path / "s.parquet", _shapes(("way/1", PARK, limit), ("way/2", PARK, limit + 1)))
    assert polygons.read_shapes(file)["polygon_id"].to_list() == ["way/1"]


def test_each_platform_has_one_file_and_one_with_no_photo_left_has_none(
    tmp_path, local, monkeypatch, hub_root, steps
):
    old = _write(tmp_path / "old.parquet", INDEX)
    stale = "polygons/mapillary/train-00000-of-00001.parquet"
    fake = FakeHub(hub_root, {stale: old, "polygons/flickr/train-00000-of-00001.parquet": old})
    monkeypatch.setattr(hub, "connect", lambda: (fake, fake))
    polygons.main()
    assert fake.deletes == [stale]
    files = sorted(path for path, _ in fake.uploads)
    assert files == [f"polygons/{name}/train-00000-of-00001.parquet" for name in ("flickr", "wikimedia")]
    assert pl.read_parquet(hub_root / files[0])["platform"].unique().to_list() == ["flickr"]
    assert "files of polygons read: started, 2 to do" in steps()
