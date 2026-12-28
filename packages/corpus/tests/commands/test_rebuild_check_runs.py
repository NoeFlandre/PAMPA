"""``pampa-corpus rebuild-check`` on the fake Hub: two overlapping extracts, and a release made from them."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest
import shapely
from pampa_common.failures import CannotRunError
from release import (
    PLACES,
    REPO,
    extract_files,
    fetched_texts,
    parquet,
    published_sentences,
    rows,
    sentence,
    shard,
)

from pampa_corpus import geofabrik, rebuild

RELEASE = "v9.0"
SHAPES = shard("polygons/shapes")
WEBSITES = shard("data/website/eng_Latn")


@pytest.fixture
def released(hugging_face, monkeypatch, tmp_path):
    """The fake Hub with extracts ``a`` and ``b``, which share place 1, and the release rebuilt from them.

    ``a`` is the smaller one, so place 1 is in region ``a``.
    """
    monkeypatch.setattr(geofabrik, "export", lambda pbf: iter([pbf.read_bytes()]))
    monkeypatch.setattr(rebuild, "ProcessPoolExecutor", lambda workers, **_: ThreadPoolExecutor(workers))
    files = extract_files({"a-latest": [0, 1], "b-latest": [1, 2, 3]})
    hugging_face.publish(geofabrik.EXTRACTS, files, tags=(geofabrik.EXTRACTS_REVISION,))

    work, first = tmp_path / "work", tmp_path / "first"
    german = {"data/wikipedia/deu_Latn": [sentence("wikipedia", "deu_Latn", "Der Wald.", 3)]}  # none in ``a``
    data = published_sentences() | german
    sentences = {shard(folder): parquet(rows(found)) for folder, found in data.items()}
    square = shapely.to_wkb(shapely.box(0, 0, 1, 1))
    old = pl.DataFrame({"polygon_id": ["way/9"], "osm_type": ["way"], "osm_id": [9], "geometry": [square]})
    old = old.with_columns(region=pl.lit("a"), name=pl.lit("old"), osm_tag=pl.lit("old"))
    for name, content in {**fetched_texts(), **sentences, SHAPES: parquet(old)}.items():
        (first / name).parent.mkdir(parents=True, exist_ok=True)
        (first / name).write_bytes(content)
    rebuild.stage_all(work, 1)
    assert rebuild.build(0, work, first, first)["problems"] == []
    out = work / "out"
    rebuilt = {str(path.relative_to(out)): path.read_bytes() for path in out.rglob("*.parquet")}
    hugging_face.publish(REPO, {**fetched_texts(), **rebuilt, "README.md": b"card"}, tags=(RELEASE,))
    return hugging_face


@pytest.fixture
def check(run, tmp_path):
    """Run the command on a revision, and return what it printed."""

    def _check(*options: object, revision: str = RELEASE, code: int = 0) -> str:
        work = tmp_path / "check"
        return str(run("rebuild-check", "--revision", revision, "--work", work, *options, code=code))

    return _check


ONE_REGION = ("--region", "a", "--neighbour", "b")


def _changed(hub, path: str, column: pl.Expr) -> str:
    """A commit whose table ``path`` has another ``column``."""
    files = {name: hub.read(REPO, name, RELEASE) for name in hub.files(REPO, RELEASE)}
    table = pl.read_parquet(io.BytesIO(files[path])).with_columns(column)
    return str(hub.publish(REPO, {**files, path: parquet(table)}))


def test_a_region_and_the_whole_release_are_rebuilt_as_published(released, check, tmp_path):
    before = released.pull_requests(REPO)
    assert "3 held, 0 failed, 0 skipped" in check(*ONE_REGION)
    # Only the region's rows were read, and of an article only what the rebuild uses.
    read = tmp_path / "check" / "release"
    assert pl.read_parquet(read / SHAPES)["polygon_id"].to_list() == ["way/1", "way/2"]
    assert set(pl.read_parquet(read / WEBSITES)["region"]) == {"a"}
    assert not (read / shard("data/wikipedia/deu_Latn")).exists()
    assert "full_text" not in pl.read_parquet(read / shard("texts/wikipedia/documents")).columns
    assert "3 held, 0 failed, 0 skipped" in check()
    assert pl.read_parquet(read / SHAPES).height == len(PLACES)
    assert released.pull_requests(REPO) == before


def test_a_region_alone_lacks_the_polygons_its_smaller_neighbour_keeps(released, check):
    printed = check("--region", "b", code=1)
    assert "FAILED: the rebuilt polygons are the published ones: 1 rows" in printed
    assert "{'polygon_id': 'way/2', 'found': 'only rebuilt', 'columns': None}" in printed
    assert "ok: the rebuilt sentences" in printed
    assert "3 held" in check("--region", "b", "--neighbour", "a")


def test_a_published_polygon_or_sentence_that_the_raw_inputs_do_not_give_fails(released, check):
    named = pl.when(pl.col("polygon_id") == "way/1").then(pl.lit("Other")).otherwise("name").alias("name")
    printed = check(*ONE_REGION, revision=_changed(released, SHAPES, named), code=1)
    assert "FAILED: the rebuilt polygons are the published ones: 1 rows" in printed
    assert "{'polygon_id': 'way/1', 'found': 'different', 'columns': ['name']}" in printed
    assert "ok: the rebuilt sentences" in printed

    moved = _changed(released, WEBSITES, pl.col("lat") + 0.001)
    printed = check(*ONE_REGION, revision=moved, code=1)
    assert "FAILED: the rebuilt sentences are the published ones: 42 rows" in printed
    assert "'columns': ['lat']" in printed


def test_a_text_without_a_polygon_fails_unless_it_is_expected(released, check):
    gone = pl.when(pl.col("region") == "a").then(pl.lit("https://gone.org")).otherwise("url").alias("url")
    commit = _changed(released, WEBSITES, gone)
    printed = check(*ONE_REGION, revision=commit, code=1)
    assert "1 texts kept their published polygons, 0 expected" in printed
    assert "3 held" in check(*ONE_REGION, "--carried", 1, revision=commit)


def test_an_unknown_region_is_refused_before_anything_is_read(released, check):
    with pytest.raises(CannotRunError, match=r"^No such region: z-latest\.$"):
        check("--region", "z")
