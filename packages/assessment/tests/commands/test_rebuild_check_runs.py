"""``pampa-assessment rebuild-check`` on the fake Hub: every pool made by the commands is made again."""

from __future__ import annotations

import hashlib

import polars as pl
import pytest
import world
from corpus import parquet

from pampa_assessment import settings
from pampa_assessment.layout import ROOT_POOLS
from pampa_assessment.prepare import eunis, worldcover

RESULTS = settings.RESULTS_DATASET
HABITATS = "eunis/sentences/yes/gemma4"
LAND = "worldcover/sentences/yes/lfm25"
PHOTOS = "worldcover/photos/gemma4"
ANSWERS = f"{LAND}/llm/predictions.parquet"


@pytest.fixture
def located(results, every_pool, run, web, tmp_path, monkeypatch):
    """The published pools with their location baseline, and the two maps on the sites that serve them."""
    for pool in (HABITATS, LAND, PHOTOS):
        run("knn-geo", "--root", every_pool / pool.replace("/", "-"), "--pool", pool)
        results.merge(RESULTS, len(results.pull_requests(RESULTS)))
    for command in ("held-out", "location-gap"):
        run(command, "--folder", tmp_path / command)
        results.merge(RESULTS, len(results.pull_requests(RESULTS)))
    web.update(world.tile_pages())
    monkeypatch.setattr(worldcover, "TILES_SHA256", world.tiles_sha256())
    tile = world.worldcover_tile(tmp_path / "land.tif")
    monkeypatch.setattr(worldcover, "tile_url", lambda _key: str(tile))
    web[eunis.MAP_URL] = world.eunis_archive(world.eunis_map(tmp_path / "habitats.tif"))
    monkeypatch.setattr(eunis, "MAP_CHECKSUM", hashlib.sha256(web[eunis.MAP_URL]).hexdigest())
    return results


@pytest.fixture
def check(run, tmp_path):
    """Run the command on some pools, and return what it printed."""

    def _check(*pools: str, region: str = world.REGION, revision: str = "main", code: int = 0) -> str:
        chosen = [option for pool in pools for option in ("--pool", pool)]
        where = ("--region", region, "--revision", revision, "--work", tmp_path / "check")
        return str(run("rebuild-check", *chosen, *where, code=code))

    return _check


def test_the_published_pools_are_made_again_and_nothing_is_uploaded(located, check, tmp_path):
    before = located.pull_requests(RESULTS)
    assert "7 held, 0 failed, 0 skipped" in check(HABITATS, LAND, PHOTOS)
    assert "7 held, 0 failed, 0 skipped" in check(HABITATS)
    left = {path.parent.parent for path in (tmp_path / "check/release").rglob("llm/predictions.parquet")}
    assert left == {tmp_path / "check/release" / HABITATS}  # nothing of the run before
    assert located.pull_requests(RESULTS) == before


FIRST = pl.int_range(pl.len()) == 0


def _first(column: str, value: pl.Expr) -> pl.Expr:
    """``value`` in ``column`` of the first row, the other rows as they are."""
    return pl.when(FIRST).then(value).otherwise(pl.col(column)).alias(column)


WRONG = pl.lit(["CROPLAND"])
FAULTS = {
    "the maps give the true classes": (
        "llm/predictions.parquet",
        _first("gold_codes", pl.lit([95], dtype=pl.List(pl.Int64))),
    ),
    "the sample is drawn in the published order": (
        "llm/predictions.parquet",
        pl.col("position").reverse(),
    ),
    "the test regions are drawn as published": ("knn/regions.parquet", ~pl.col("test")),
    "the nearest neighbours by location answer as published": (
        "location/predictions.parquet",
        _first("predicted", WRONG),
    ),
    "the published neighbours by text vote for the published answers": (
        "knn/predictions.parquet",
        _first("predicted", WRONG),
    ),
    "the raw answers of the model give the published classes": (
        "llm/predictions.parquet",
        _first("predicted", WRONG),
    ),
    "the answers give the published scores": ("knn/metrics.parquet", pl.col("micro_f1") + 0.01),
}


@pytest.mark.parametrize("promise", FAULTS)
def test_a_published_value_that_is_not_made_again_fails(located, check, promise):
    name, change = FAULTS[promise]
    files = {path: located.read(RESULTS, path) for path in located.files(RESULTS)}
    path = f"{LAND}/{name}"
    table = pl.read_parquet(files[path]).with_columns(change)
    located.publish(RESULTS, {**files, path: parquet(table)})
    printed = check(LAND, code=1)
    assert f"FAILED: {promise}: " in printed
    assert LAND in printed


def test_a_photo_on_another_class_is_found(located, check):
    path = f"{PHOTOS}/llm/predictions.parquet"
    files = {name: located.read(RESULTS, name) for name in located.files(RESULTS)}
    moved = pl.read_parquet(files[path]).with_columns(_first("gold_codes", pl.lit([95], pl.List(pl.Int64))))
    located.publish(RESULTS, {**files, path: parquet(moved)})
    assert "FAILED: the maps give the true classes: 1 rows" in check(PHOTOS, code=1)


def test_a_region_without_a_text_is_not_a_success(located, check):
    printed = check(LAND, region="nowhere", code=1)
    assert "FAILED: the maps give the true classes: 1 rows" in printed
    assert "no text in nowhere" in printed


def test_a_release_named_by_its_tag_is_the_one_compared(located, check):
    files = {path: located.read(RESULTS, path) for path in located.files(RESULTS)}
    located.publish(RESULTS, files, tags=("v1",))
    located.publish(RESULTS, {**files, ANSWERS: files[f"{HABITATS}/llm/predictions.parquet"]})
    assert "7 held" in check(LAND, revision="v1")


def test_the_pools_checked_every_week_exist():
    assert {HABITATS, LAND, PHOTOS} <= set(ROOT_POOLS)
