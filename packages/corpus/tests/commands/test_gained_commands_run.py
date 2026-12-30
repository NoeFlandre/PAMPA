"""The commands that list and read the texts of the places that the shared rule adds, on the fake Hub."""

from __future__ import annotations

import gzip
import hashlib
import json
from functools import partial

import polars as pl
import pytest
import release
from huggingface_hub import CommitOperationAdd
from pampa_common.failures import CannotRunError
from rehearsal.in_process import gpu_libraries

from pampa_corpus import contracts, geofabrik
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import reading, sitelinks, split, splitting, web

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


@pytest.fixture
def models(gained, monkeypatch):
    """SaT and its tokenizer on the fake Hub, and the stand-ins of the libraries that run the models."""
    for repo, revision in (
        (split.SAT_REPO, split.SAT_REVISION),
        (split.TOKENIZER_REPO, split.TOKENIZER_REVISION),
    ):
        gained.publish(repo, {"config.json": b"{}"}, "model", tags=(revision,))
    with gpu_libraries(monkeypatch):
        yield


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


@pytest.mark.usefixtures("sites", "models")
def test_the_new_texts_are_split_into_sentences_in_their_pull_request(listed, gained, run, tmp_path):
    folder, _ = listed
    run("gained-read", "--folder", folder)
    run("gained-texts", "--folder", folder, "--out", tmp_path / "out")
    release.publish(gained)
    added = [
        CommitOperationAdd(str(path.relative_to(tmp_path / "out")), path.read_bytes())
        for path in sorted((tmp_path / "out").rglob("*.parquet"))
    ]
    stored = {**release.fetched_texts(), **release.close_editions()}
    texts = [CommitOperationAdd(name, content) for name, content in stored.items()]
    gained.commit(REPO, "dataset", "refs/pr/1", [*added, *texts], "The new texts")
    before = {path: gained.read(REPO, path, "refs/pr/1") for path in gained.files(REPO, "refs/pr/1")}

    fill = ("split-new-fill", "--pr", 1, "--folder", tmp_path / "gained", "--work", tmp_path / "fill")
    Bucket(splitting.BUCKET).create()
    with pytest.raises(CannotRunError, match="No text was split"):
        run(*fill)
    planned = str(run("split-new-plan", "--pr", 1, "--work", tmp_path / "plan"))
    assert json.loads(planned[planned.rindex("{") :]) == {"pages": 1, "articles": 1, "unsplit": 1}
    with pytest.raises(CannotRunError, match="Work shards are left"):
        run(*fill)
    assert json.loads(run("split-new-pending"))[0]["remaining"] == 3
    assert "3 shards split" in run("split-new-work", "--work", tmp_path / "gpu")
    assert splitting.work(tmp_path / "gpu", 0, 60, Bucket(splitting.BUCKET)) == 0
    again = str(run("split-new-plan", "--pr", 1, "--work", tmp_path / "again"))
    assert json.loads(again[again.rindex("{") :]) == {"pages": 0, "articles": 0, "unsplit": 0}

    assert "4 sentences added" in run(*fill)
    after = {path: gained.read(REPO, path, "refs/pr/1") for path in gained.files(REPO, "refs/pr/1")}
    changed = [path for path, content in after.items() if before.get(path) != content]
    made = pl.concat(
        pl.read_parquet(after[path]).filter(pl.col("polygon_ids").list.first().str.starts_with("relation/"))
        for path in changed
    ).sort("source")
    assert made.select("source", "text", "language", "polygon_ids").rows() == [
        (
            "website",
            "Une nouvelle forêt de grands chênes pousse ici depuis cent ans.",
            "fra_Latn",
            ["relation/3"],
        ),
        ("wikipedia", "Un lac profond.", "fra_Latn", ["relation/2", "relation/3"]),
    ]
    assert made["label_lfm25"].null_count() == made["translation"].null_count() == 2

    # The article never split comes with them, at its published place. The other one is not split twice.
    never_split = pl.read_parquet(after[release.shard("data/wikipedia/arz_Arab")])
    assert never_split.select("text", "language", "polygon_ids", "name").rows() == [
        ("Ghaba. ", "arz_Arab", ["way/1"], "Place 0"),
        ("Bohayra.", "arz_Arab", ["way/1"], "Place 0"),
    ]
    english = release.shard("data/wikipedia/eng_Latn")
    assert after[english] == before[english]
    again = str(run("split-new-plan", "--pr", 1, "--work", tmp_path / "after"))
    assert json.loads(again[again.rindex("{") :])["unsplit"] == 0
