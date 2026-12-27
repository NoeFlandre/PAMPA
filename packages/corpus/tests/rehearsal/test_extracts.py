"""The jobs that read the Geofabrik extracts: the count and map of polygons, and the rebuild."""

from __future__ import annotations

import hashlib
import io
import json

import polars as pl
import pytest
import shapely
from huggingface_hub import CommitOperationAdd
from lines import cpu
from release import PLACES, REPO, page, parquet, shard

from pampa_corpus import geofabrik

STEMS = ("a-latest", "b-latest", "c-latest")
COUNT = cpu("FIRST=0 WORKERS=2 SHARDS=2", "geofabrik_count_job.sh")


def extract(places: list[int]) -> bytes:
    """What osmium exports from an extract: the polygons of some places, each with its website."""
    lines = []
    for place in places:
        lat, lon = PLACES[place]
        box = shapely.to_wkb(shapely.box(lon - 0.1, lat - 0.1, lon + 0.1, lat + 0.1), hex=True)
        tags = json.dumps({"landuse": "forest", "name": f"Place {place}", "website": page(place)})
        lines.append(f"{box}\tway\t{place + 1}\t{tags}\n")
    return "".join(lines).encode()


@pytest.fixture
def extracts(corpus):
    """Three extracts: the third one overlaps the second."""
    data = dict(zip(STEMS, map(extract, ([0], [1, 2], [2, 3])), strict=True))
    index = "file,sha256\n" + "".join(
        f"{stem}.osm.pbf,{hashlib.sha256(content).hexdigest()}\n" for stem, content in data.items()
    )
    files = {f"{stem}.osm.pbf": content for stem, content in data.items()}
    corpus.hub.publish(
        geofabrik.EXTRACTS, {**files, geofabrik.INDEX: index.encode()}, tags=(geofabrik.EXTRACTS_REVISION,)
    )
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
    numbers = range(len(PLACES))
    documents = {
        "document_id": [f"article-{i}" for i in numbers],
        "language": ["fr"] * len(PLACES),
        "project": ["wikipedia"] * len(PLACES),
        "revision_id": [100 + i for i in numbers],
    }
    descriptions = {
        "description_identity": pl.String,
        "osm_type": pl.String,
        "osm_id": pl.Int64,
        "sentences": pl.List(pl.String),
    }
    tables = {
        "osm/wiki_links": pl.DataFrame(
            {"document_id": documents["document_id"], "osm_id": [2 * (i + 1) for i in numbers]}
        ),
        "osm/descriptions": pl.DataFrame(schema=descriptions),
        "wikipedia/documents": pl.DataFrame(documents),
        "wikivoyage/documents": pl.DataFrame(documents).clear(),
    }
    added = [CommitOperationAdd(shard(f"texts/{name}"), parquet(table)) for name, table in tables.items()]
    extracts.hub.commit(REPO, "dataset", "refs/pr/1", added, "Texts")
    return extracts


def test_a_rebuild_can_die_at_any_write(texts):
    texts.survives(cpu("PR=1 WORKERS=2", "rebuild_job.sh"))
    report = json.loads(texts.hub.read(REPO, "provenance/v5/rebuild.json", "refs/pr/1"))
    assert report["problems"] == []
    assert report["carried"]["rows"] == 0
    shapes = pl.read_parquet(io.BytesIO(texts.hub.read(REPO, shard("polygons/shapes"), "refs/pr/1")))
    assert shapes["polygon_id"].to_list() == [f"way/{i + 1}" for i in range(len(PLACES))]
