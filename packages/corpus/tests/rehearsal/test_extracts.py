"""The jobs that read the Geofabrik extracts: the count and map of polygons, and the rebuild."""

from __future__ import annotations

import io
import json
import re

import polars as pl
import pytest
from huggingface_hub import CommitOperationAdd
from lines import cpu
from release import PLACES, REPO, extract_files, fetched_texts, parquet, shard

from pampa_corpus import geofabrik

STEMS = ("a-latest", "b-latest", "c-latest")
COUNT = cpu("FIRST=0 WORKERS=2 SHARDS=2", "geofabrik_count_job.sh")


@pytest.fixture
def extracts(corpus):
    """Three extracts: the third one overlaps the second."""
    files = extract_files(dict(zip(STEMS, ([0], [1, 2], [2, 3]), strict=True)))
    corpus.hub.publish(geofabrik.EXTRACTS, files, tags=(geofabrik.EXTRACTS_REVISION,))
    return corpus


def test_the_polygons_are_counted_then_drawn(extracts):
    extracts.job(COUNT)
    cells = extracts.cluster.home() / "geofabrik-cells"
    assert sorted(path.stem for path in cells.iterdir()) == list(STEMS)
    for number in range(386 - len(STEMS)):  # the map wants the cells of all the extracts
        (cells / f"empty-{number}.parquet").write_bytes(parquet(pl.DataFrame(schema=geofabrik.SCHEMA)))
    other = extracts.cluster.run(extracts.cluster.submit(cpu("geofabrik_map_job.sh")))
    assert other.status == 1
    assert "FAIL: 846,079,346 polygons expected" in other.output()
    job = extracts.job(cpu("POLYGONS=4", "geofabrik_map_job.sh"))
    assert "4 polygons" in job.output()
    assert {geofabrik.MAP, geofabrik.COUNTS} <= set(extracts.hub.files(geofabrik.EXTRACTS, "refs/pr/1"))


def test_a_count_submitted_again_only_counts_what_is_missing(extracts):
    extracts.job(COUNT)
    first, second = (extracts.cluster.home() / "geofabrik-cells" / f"{stem}.parquet" for stem in STEMS[:2])
    written = first.stat().st_mtime_ns
    second.unlink()
    extracts.job(COUNT)
    assert (first.stat().st_mtime_ns, pl.read_parquet(second).height) == (written, 2)


@pytest.fixture
def texts(extracts):
    """The fetched texts in the pull request: each place has an article, and no description."""
    added = [CommitOperationAdd(name, content) for name, content in fetched_texts().items()]
    extracts.hub.commit(REPO, "dataset", "refs/pr/1", added, "Texts")
    return extracts


def test_a_rebuild_can_die_at_any_write(texts):
    texts.survives(cpu("PR=1 WORKERS=2", "rebuild_job.sh"))
    report = json.loads(texts.hub.read(REPO, "provenance/v5/rebuild.json", "refs/pr/1"))
    assert report["problems"] == []
    assert report["carried"]["rows"] == 0
    shapes = pl.read_parquet(io.BytesIO(texts.hub.read(REPO, shard("polygons/shapes"), "refs/pr/1")))
    assert shapes["polygon_id"].to_list() == [f"way/{i + 1}" for i in range(len(PLACES))]


def test_the_whole_corpus_is_rebuilt_and_compared_with_a_version(texts):
    texts.cluster.run(texts.cluster.submit(cpu("PR=1 WORKERS=2", "rebuild_job.sh")))
    texts.hub.merge(REPO, 1)
    same = texts.cluster.run(texts.cluster.submit(cpu("CARRIED=0", "rebuild_check_job.sh main")))
    assert same.status == 0, same.output()
    assert "3 held, 0 failed, 0 skipped" in same.output()
    assert re.search(r"used \d+\.\d GB of memory", same.output())
    assert texts.hub.pull_requests(REPO) == ["refs/pr/1"]
