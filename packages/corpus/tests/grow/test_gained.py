import json

import polars as pl
import shapely

from pampa_corpus import extract, geofabrik
from pampa_corpus.defaults import Source
from pampa_corpus.grow import gained

LAKE = {"natural": "water", "name": "Lac", "wikidata": "Q7", "website": "https://lac.org"}


def _polygons(*rows) -> pl.DataFrame:
    wkb = shapely.to_wkb(shapely.box(0, 0, 0.01, 0.01))
    table = [("relation", osm_id, tags.get("name"), json.dumps(tags), wkb) for osm_id, tags in rows]
    return pl.DataFrame(table, schema=extract.SCHEMA, orient="row")


def _gains(monkeypatch) -> None:
    lake = _polygons((1, LAKE))
    both = {Source.DESCRIPTION: lake.clear(), Source.WEBSITE: lake, Source.WIKI: lake}
    monkeypatch.setattr(extract, "gained", lambda pbf: both)


def test_an_extract_gives_its_polygons_pages_and_articles(monkeypatch, tmp_path):
    _gains(monkeypatch)
    tables = gained.of_extract(tmp_path / "x.osm.pbf", "x-latest")
    polygons = tables[gained.POLYGONS]
    assert polygons.select("polygon_id", "source", "stem", "osm_tag").rows() == [
        ("relation/1", "website", "x-latest", "natural=water"),
        ("relation/1", "wiki", "x-latest", "natural=water"),
    ]
    assert tables[gained.PAGES].rows() == [("https://lac.org", "relation/1")]
    assert tables[gained.ARTICLES].rows() == [("relation/1", "Q7", None, None)]
    done = tables[gained.DONE]
    assert done.columns == ["source", "polygons"]
    assert done.rows() == [("description", 0), ("website", 1), ("wiki", 1)]


def test_a_scan_goes_on_where_it_stopped(monkeypatch, tmp_path, capsys):
    _gains(monkeypatch)
    asked, out, work = [], tmp_path / "out", tmp_path / "work"

    def download(repo, path, rev, dest):
        assert (repo, rev) == (geofabrik.EXTRACTS, geofabrik.EXTRACTS_REVISION)
        asked.append(path)
        dest.mkdir(exist_ok=True)
        (dest / path).touch()
        return dest / path

    monkeypatch.setattr(gained.hub, "download", download)
    monkeypatch.setattr(geofabrik, "check", lambda paths, index: None)
    gained.scan(["a-latest"], out, work)
    gained.scan(["a-latest", "b-latest"], out, work)
    assert asked == ["extracts.csv", "a-latest.osm.pbf", "extracts.csv", "b-latest.osm.pbf"]
    assert sorted(path.name for path in work.iterdir()) == ["extracts.csv"]
    for folder in (gained.POLYGONS, gained.PAGES, gained.ARTICLES, gained.DONE):
        assert len(list((out / folder).iterdir())) == 2
    assert set(pl.read_parquet(out / gained.POLYGONS / "b-latest.parquet")["stem"]) == {"b-latest"}
    printed = capsys.readouterr().out
    assert "Z extracts scanned: started, 2 to do\n" in printed
    assert "Z b-latest: done\n" in printed
