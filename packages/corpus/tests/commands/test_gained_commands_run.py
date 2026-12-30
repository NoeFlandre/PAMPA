"""The commands that list and read the texts of the places that the shared rule adds, on the fake Hub."""

from __future__ import annotations

import gzip
import hashlib

import polars as pl
import pytest
import release

from pampa_corpus import geofabrik
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import sitelinks

RELEASE = "v9.0"
REGION = "testland-latest"
PAGES = {
    "field": ["website"] * 3,
    "url": [release.page(0), release.page(1), "https://elsewhere.org"],
    "text": ["Un bois.", None, "Loin."],
    "text_status": ["success", "fetch_error", "success"],
}
LINKS = "VALUES (1,9,'frwiki','Lac'),(2,9,'dewiki','See'),(3,9,'arzwiki','x'),(4,1,'frwiki','y');\n"


def _relations(places: range, **tags: str) -> bytes:
    """What osmium gives for relations of one outer ring at ``places``, with ``tags`` beside their website."""
    exported = release.extract_files({"x": places})["x.osm.pbf"].replace(b"\tway\t", b"\trelation\t")
    more = "".join(f'"{key}": "{value}", ' for key, value in tags.items()).encode()
    return exported.replace(b'"website": ', more + b'"website": ')


@pytest.fixture
def gained(hugging_face, monkeypatch, tmp_path):
    """The release and the extracts: four new places, one of an entity it has and three of one it has not."""
    monkeypatch.setattr(geofabrik, "export", lambda pbf: iter([pbf.read_bytes()]))
    content = _relations(range(1), wikidata="Q1") + _relations(range(1, 3), wikidata="Q9")
    content += _relations(range(3, 4), wikipedia="fr:Étang")
    index = f"file,sha256\n{REGION}.osm.pbf,{hashlib.sha256(content).hexdigest()}\n"
    extracts = {f"{REGION}.osm.pbf": content, geofabrik.INDEX: index.encode()}
    hugging_face.publish(geofabrik.EXTRACTS, extracts, tags=(geofabrik.EXTRACTS_REVISION,))
    texts = {release.shard("texts/website/pages"): release.parquet(pl.DataFrame(PAGES))}
    hugging_face.publish(REPO, {**release.fetched_texts(), **texts}, tags=(RELEASE,))
    dump = tmp_path / "links.sql.gz"
    dump.write_bytes(gzip.compress(LINKS.encode()))
    monkeypatch.setattr(sitelinks, "fetch", lambda _: dump)
    return hugging_face


@pytest.fixture
def listed(gained, run, tmp_path):
    """The lists of what to read for those places, and what the command printed."""
    folder, out, work = tmp_path / "gained", tmp_path / "listed", tmp_path / "work"
    run("gained-scan", "--out", folder, "--work", work)
    options = ("--folder", folder, "--revision", RELEASE, "--out", out, "--work", work)
    return out, str(run("gained-list", *options))


def test_the_lists_hold_only_what_the_release_does_not_have(gained, listed):
    out, printed = listed
    assert printed.splitlines()[-5:] == [
        "4 places gained",
        "4 places that name a text",
        "1 places with a text of the release",
        "2 pages to read",  # not the one of place 1, which the release could not read
        "3 articles to read",
    ]
    pages = pl.read_parquet(out / "pages.parquet")
    assert pages.rows() == [(release.page(2), ["relation/3"]), (release.page(3), ["relation/4"])]
    articles = pl.read_parquet(out / "articles.parquet")
    assert articles.select("language", "title", "wikidata", "polygon_ids").rows() == [
        ("de", "See", "Q9", ["relation/2", "relation/3"]),
        ("fr", "Lac", "Q9", ["relation/2", "relation/3"]),
        ("fr", "Étang", None, ["relation/4"]),
    ]
    assert articles["url"][1] == "https://fr.wikipedia.org/wiki/Lac"
    known = pl.read_parquet(out / "known.parquet").rows()
    assert sorted(known) == [("article-0", ["relation/1"]), (release.page(0), ["relation/1"])]
    assert gained.pull_requests(REPO) == []
