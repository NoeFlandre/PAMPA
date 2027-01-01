"""The commands that list and read the texts of the places that the shared rule adds, on the fake Hub."""

from __future__ import annotations

import gzip
import hashlib
from functools import partial

import polars as pl
import pytest
import release
from pampa_common.failures import CannotRunError

from pampa_corpus import contracts, geofabrik
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import reading, sitelinks, web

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


ARTICLE = """<html><script>RLCONF={"wgArticleId":77,"wgRevisionId":1077}</script><body>
<div id="mw-content-text"><div class="mw-parser-output"><p>Un lac profond.</p></div></div></body></html>"""
PAGE = "<html><body><article><p>Une nouvelle forêt de grands chênes pousse ici depuis cent ans.</p></article>"


@pytest.fixture
def sites(monkeypatch):
    """The sites of the new places: one page and one article answer, the others are gone."""
    asked = []

    def ask(url: str) -> web.Answer:
        asked.append(url)
        answers = {release.page(2): PAGE, "https://fr.wikipedia.org/wiki/Lac": ARTICLE}
        headers = {"content-type": "text/html"}
        return web.Answer(200, headers, answers[url].encode()) if url in answers else web.Answer(404, {})

    monkeypatch.setattr(reading, "Web", partial(web.Web, gap_s=0, ask=ask, hosts=lambda _: ["93.184.216.34"]))
    return asked


def test_the_texts_read_become_tables(listed, sites, run, tmp_path):
    folder, _ = listed
    with pytest.raises(CannotRunError, match="No pages were read"):
        run("gained-texts", "--folder", folder, "--out", tmp_path / "none")
    assert "time is up" in str(run("gained-read", "--folder", folder, "--budget-minutes", -1))
    assert "everything is read" in str(run("gained-read", "--folder", folder))
    del sites[:]
    run("gained-read", "--folder", folder, "--sample", 1)
    assert sites == []  # a second run asks nothing again

    printed = str(run("gained-texts", "--folder", folder, "--out", tmp_path / "out"))
    assert printed.splitlines()[-7:] == [
        "1 pages with a text",
        "1 pages without one",
        "0 pages still to read",
        "1 articles with a text",
        "2 articles without one",
        "0 articles still to read",
        "2 links to known texts",
    ]
    assert contracts.problems(tmp_path / "out") == []
    pages = pl.read_parquet(tmp_path / "out/texts/added/pages/*.parquet")
    assert pages.select("url", "text_status", "reason", "polygon_ids").rows() == [
        (release.page(2), "success", None, ["relation/3"]),
        (release.page(3), "fetch_error", "http_404", ["relation/4"]),
    ]
    articles = pl.read_parquet(tmp_path / "out/texts/added/articles/*.parquet").filter(text_status="success")
    assert articles.select("language", "page_id", "revision_id", "wikidata").row(0) == ("fr", 77, 1077, "Q9")
    assert [section["text"] for section in articles["sections"][0]] == ["Un lac profond."]


def test_a_page_read_before_the_check_knew_it_is_left_out(listed, sites, run, tmp_path):
    folder, _ = listed
    run("gained-read", "--folder", folder)
    for file in (folder / "read/pages").glob("*.parquet"):
        text = pl.when(text_status="success").then(pl.lit("Situs judi: slot gacor, togel")).otherwise("text")
        pl.read_parquet(file).with_columns(text=text).write_parquet(file)
    assert "0 pages with a text" in str(run("gained-texts", "--folder", folder, "--out", tmp_path / "out"))
    pages = pl.read_parquet(tmp_path / "out/texts/added/pages/*.parquet")
    assert pages.select("text", "text_status", "reason").rows() == [
        (None, "fetch_error", "squatted"),
        (None, "fetch_error", "http_404"),
    ]
