"""The commands that add texts, on the fake Hub: the stand-in for SaT cuts after a full stop and its space."""

from __future__ import annotations

import json
from functools import partial

import polars as pl
import pytest
import release
from pampa_common.failures import CannotRunError
from rehearsal.in_process import gpu_libraries

from pampa_corpus import crosscheck, geofabrik, links
from pampa_corpus.build.assemble import hashed
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import archive, split, web, wiki
from pampa_corpus.grow import run as grow_run
from pampa_corpus.translate import models

RELEASE = "v9.0"
WEBSITE_LINKS = "texts/osm/website_links"
PAGE, OLD_PAGE, LOST_PAGE = release.page(0), release.page(1), release.page(3)
SENTENCES = pl.List(pl.String)


@pytest.fixture
def sat(hugging_face, monkeypatch):
    """The fake Hub with SaT, its tokenizer and GlotLID, and the stand-ins of the libraries that run them."""
    for repo, revision in (
        (split.SAT_REPO, split.SAT_REVISION),
        (split.TOKENIZER_REPO, split.TOKENIZER_REVISION),
    ):
        hugging_face.publish(repo, {"config.json": b"{}"}, "model", tags=(revision,))
    glotlid = {models.GLOTLID_FILE: b"GlotLID"}
    hugging_face.publish(models.GLOTLID_REPO, glotlid, "model", tags=(models.GLOTLID_REVISION,))
    with gpu_libraries(monkeypatch):
        yield hugging_face


def test_sat_cuts_at_the_end_of_a_line_only_when_asked(sat):
    splitter = split.Sat()
    assert splitter(["One. Two\nlines.", "Three."], lines=False) == [["One. ", "Two\nlines."], ["Three."]]
    assert splitter(["One. Two\nlines."], lines=True) == [["One. ", "Two", "lines."]]


def _row(source: str, document: str, at: int, text: str, place: int) -> dict[str, object]:
    row = release.sentence(source, "fra_Latn", text, place)
    return {**row, "id": hashed(pl.Series([f"{source}\x1f{document}\x1f{at}"]))[0]}


@pytest.fixture
def stored(sat):
    """A release whose rows of two places come from a page, an article, and a page that v4.0 split."""
    data = {
        "data/website/fra_Latn": [
            _row("website", PAGE, 0, "Un bois.", 0),
            _row("website", PAGE, 2, "Un lac.", 0),
            _row("website", OLD_PAGE, 7, "Autre règle.", 1),
        ],
        "data/wikipedia/fra_Latn": [
            _row("wikipedia", "article-0", 0, "Une forêt. ", 0),
            _row("wikipedia", "article-0", 1, "Un pré.", 0),
        ],
    }
    pages = pl.DataFrame(
        {
            "field": ["contact_website", "website", "website"],
            "url": [PAGE, PAGE, OLD_PAGE],
            "text": ["Un bois. 42\nUn lac.", "Un bois. 42\nUn lac.", "Autre règle."],
            "text_status": "success",
            "sentences": pl.Series([["Un bois."], ["Un bois."], None], dtype=SENTENCES),
        }
    )
    sections = pl.DataFrame(
        {
            "document_id": ["article-0", "article-0", "article-1"],
            "project": "wikipedia",
            "language": "fr",
            "revision_id": [100, 100, 101],
            "section_index": [1, 0, 0],
            "text": ["Un pré.", "Une forêt. ", "Sans ligne."],
        }
    )
    files = {
        **{release.shard(folder): release.parquet(release.rows(rows)) for folder, rows in data.items()},
        **release.fetched_texts(),
        release.shard("texts/website/pages"): release.parquet(pages),
        release.shard("texts/wikipedia/sections"): release.parquet(sections),
        release.shard("texts/wikivoyage/sections"): release.parquet(sections.clear()),
    }
    sat.publish(REPO, files, tags=(RELEASE,))
    return sat


@pytest.fixture
def check(stored, run, tmp_path):
    def _check(*options: object, revision: str = RELEASE, code: int = 0) -> str:
        work = ("--region", "testland", "--work", tmp_path / "check")
        return str(run("grow-check", "--revision", revision, *work, *options, code=code))

    return _check


def test_the_stored_texts_of_a_region_give_its_published_sentences(stored, check):
    before = stored.pull_requests(REPO)
    assert "PASS: sentences made again, of 4: 1.0000 (at least 0.999)" in check()
    assert "PASS: rows as published once added again, of 5: 1.0000 (at least 1.0)" in check("--at-least", 1)
    assert stored.pull_requests(REPO) == before


def test_a_sentence_that_its_text_does_not_give_fails_unless_enough_do(stored, check):
    path = release.shard("data/wikipedia/fra_Latn")
    files = {name: stored.read(REPO, name, RELEASE) for name in stored.files(REPO, RELEASE)}
    rows = release.rows(
        [_row("wikipedia", "article-0", at, text, 0) for at, text in enumerate(("Une ville.", "Un pré."))]
    )
    commit = stored.publish(REPO, {**files, path: release.parquet(rows)})
    printed = check(revision=commit, code=1)
    assert "FAIL: sentences made again, of 4: 0.7500 (at least 0.999)" in printed
    assert "'found': 'different', 'columns': ['text']" in printed
    assert "PASS" in check("--at-least", 0.75, revision=commit)


# --- grow ---------------------------------------------------------------------------------------------------

NEW = """<html><body><article><p>Une nouvelle forêt de grands chênes pousse ici. Elle a cent ans et beaucoup
de champignons.</p></article></body></html>"""
LAKE = "https://fr.wikipedia.org/wiki/Lac"
ARTICLE = """<html><script>RLCONF={"wgArticleId":77,"wgRevisionId":1077}</script><body>
<div id="mw-content-text"><div class="mw-parser-output"><p>Un lac profond. Il est froid.</p></div></div>
</body></html>"""
SHAPES, DATA = "polygons/shapes", "data/website/fra_Latn"


@pytest.fixture
def growing(stored, monkeypatch):
    """The release above, whose extract also has two places with a page that it never read, and the sites.

    ``places`` 0 to 2 have a published polygon. The last one has none.
    """
    monkeypatch.setattr(geofabrik, "export", lambda pbf: iter([pbf.read_bytes()]))
    stored.publish(
        geofabrik.EXTRACTS,
        release.extract_files({"testland-latest": range(4)}),
        tags=(geofabrik.EXTRACTS_REVISION,),
    )
    shapes = pl.read_parquet(release.shapes()).head(3)
    files = {name: stored.read(REPO, name, RELEASE) for name in stored.files(REPO, RELEASE)}
    # A file for the regions before the one of the new rows, one for theirs, and one for the regions after.
    rows = pl.read_parquet(files.pop(release.shard(DATA)))
    for number, region in enumerate(("france", "testland", "zambia")):
        ids = pl.col("id") + region if region != "testland" else pl.col("id")
        files[release.shard(DATA, number, 3)] = release.parquet(rows.with_columns(ids, region=pl.lit(region)))
    stored.publish(REPO, {**files, release.shard(SHAPES): release.parquet(shapes)}, tags=("v9.1",))

    asked = []

    def ask(url: str) -> web.Answer:
        asked.append(url)
        answers = {
            release.page(2): NEW,
            release.page(3): NEW.replace("Une", "Encore une"),
            f"{wiki.ENTITY}Q9.json": json.dumps(
                {"entities": {"Q9": {"sitelinks": {"frwiki": {"url": LAKE}}}}}
            ),
            LAKE: ARTICLE,
        }
        headers = {"content-type": "application/json" if url.endswith(".json") else "text/html"}
        return web.Answer(200, headers, answers[url].encode()) if url in answers else web.Answer(404, {})

    monkeypatch.setattr(web, "Web", partial(web.Web, gap_s=0, ask=ask, hosts=lambda _: ["93.184.216.34"]))
    return asked


def test_the_new_pages_of_a_region_join_the_file_of_their_region(stored, growing, run, tmp_path):
    before = stored.pull_requests(REPO)
    options = ("--region", "testland", "--revision", "v9.1", "--work", tmp_path)
    printed = str(run("grow", *options))
    path = release.shard(DATA, 1, 3)
    assert "pages: 2 success" in printed
    pages, shapes = release.shard("texts/website/pages", 1, 2), release.shard(SHAPES, 1, 2)
    files = sorted(str(tmp_path / "out" / name) for name in (path, pages, shapes))
    assert sorted(printed.splitlines()[-3:]) == files
    assert sorted(str(file) for file in (tmp_path / "out").rglob("*") if file.is_file()) == files
    made = pl.read_parquet(tmp_path / "out" / pages)
    assert made.select("field", "url", "sentences").rows() == [
        ("website", release.page(2), None),
        ("website", release.page(3), None),
    ]
    assert pl.read_parquet(tmp_path / "out" / shapes)["polygon_id"].to_list() == ["way/4"]

    rows = pl.read_parquet(tmp_path / "out" / path)
    old = pl.read_parquet(stored.read(REPO, path, "v9.1"))
    assert rows.join(old, on="id", how="semi", maintain_order="left").equals(old)
    new = rows.join(old, on="id", how="anti")
    assert new["url"].unique().sort().to_list() == [release.page(2), release.page(3)]
    assert new["polygon_ids"].explode().unique().sort().to_list() == ["way/3", "way/4"]
    assert set(new["license"]) == {"other"}
    assert new["translation"].null_count() == new["label_gemma4"].null_count() == new.height
    # The published polygon keeps its place. The new one is measured.
    assert new.filter(url=release.page(2))["area_m2"].unique().to_list() == [300.0]
    assert new.filter(pl.col("url").eq(release.page(3)) & (pl.col("area_m2") < 1e6)).is_empty()
    assert stored.pull_requests(REPO) == before

    # The pages that a run read are not asked again, and a newer extract can be given.
    del growing[:]
    pbf = tmp_path / "newer.osm.pbf"
    pbf.write_bytes(release.extract_files({"x": [0, 2]})["x.osm.pbf"])
    assert "pages: 1 success" in str(run("grow", *options, "--pbf", pbf))
    assert growing == []


def test_a_region_without_a_new_page_changes_no_file(stored, growing, run, tmp_path):
    pbf = tmp_path / "older.osm.pbf"
    pbf.write_bytes(release.extract_files({"x": [0, 1]})["x.osm.pbf"])
    run("grow", "--region", "testland", "--revision", "v9.1", "--work", tmp_path, "--pbf", pbf)
    assert growing == []
    assert not (tmp_path / "out").exists()


def test_a_language_without_a_file_gets_one(stored, growing, run, tmp_path):
    files = {name: stored.read(REPO, name, "v9.1") for name in stored.files(REPO, "v9.1")}
    commit = stored.publish(REPO, {name: data for name, data in files.items() if not name.startswith(DATA)})
    printed = str(run("grow", "--region", "testland", "--revision", commit, "--work", tmp_path))
    assert str(tmp_path / "out" / release.shard(DATA)) in printed.splitlines()


@pytest.fixture
def with_article(tmp_path):
    """An extract with a new web page, and a new polygon that names an entity of Wikidata."""
    pbf = tmp_path / "newer.osm.pbf"
    website = json.dumps(release.page(3)).encode()
    exported = release.extract_files({"x": [2, 3]})["x.osm.pbf"]
    pbf.write_bytes(exported.replace(b'"website": ' + website, b'"wikidata": "Q9"'))
    return pbf


def test_the_new_articles_of_a_region_join_the_file_of_their_region(
    stored, growing, run, tmp_path, with_article
):
    pbf = with_article
    printed = str(run("grow", "--region", "testland", "--revision", "v9.1", "--work", tmp_path, "--pbf", pbf))
    assert "articles: 1 success" in printed
    path = tmp_path / "out" / release.shard("data/wikipedia/fra_Latn")
    assert str(path) in printed.splitlines()
    new = pl.read_parquet(path).filter(url=release.ARTICLE.format(1077))
    assert [text.strip() for text in new["text"]] == ["Un lac profond.", "Il est froid."]
    assert new["polygon_ids"].to_list() == [["way/4"], ["way/4"]]
    assert set(new["license"]) == {"CC-BY-SA-4.0"}


@pytest.fixture
def rebuilt(stored, growing):
    """The release above, rebuilt with ``pampa_corpus.links``: each address and description has its places."""
    descriptions = release.shard("texts/osm/descriptions")
    tags = pl.read_parquet(stored.read(REPO, descriptions, "main"))
    places = pl.DataFrame({"polygon_id": ["way/1", "way/2"], "url": [PAGE, OLD_PAGE]})
    files = {name: stored.read(REPO, name, "main") for name in stored.files(REPO, "main")}
    files[descriptions] = release.parquet(links.descriptions(tags))
    files[release.shard(WEBSITE_LINKS)] = release.parquet(places)
    stored.publish(REPO, files)
    return stored


def test_a_pull_request_holds_the_release_and_what_the_new_sentences_need(
    rebuilt, run, tmp_path, with_article
):
    options = ("--region", "testland", "--work", tmp_path / "work", "--pbf", with_article, "--propose")
    printed = str(run("grow", *options))
    assert printed.splitlines()[-1] == "make next-steps DATASET=corpus REVISION=refs/pr/1"
    assert rebuilt.messages(REPO, "refs/pr/1") == ["New texts of testland"]
    names = rebuilt.files(REPO, "refs/pr/1")
    wiki = "texts/osm/wiki_links"
    for folder in (SHAPES, "texts/website/pages", wiki, WEBSITE_LINKS, "texts/wikipedia/documents"):
        assert [name for name in names if name.startswith(folder)] == [
            release.shard(folder, i, 2) for i in range(2)
        ]
        assert rebuilt.read(REPO, release.shard(folder, 0, 2), "refs/pr/1") == rebuilt.read(
            REPO, release.shard(folder), "main"
        )
    root = tmp_path / "proposed"
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(rebuilt.read(REPO, name, "refs/pr/1"))
    assert crosscheck.texts_broken(root).rows() == []
    assert crosscheck.polygons_broken(root).rows() == []
    assert crosscheck.pages_broken(root).rows() == []
    # The release of this test repeats some rows in two other regions.
    assert set(crosscheck.places_broken(root)["region"]) <= {"france", "zambia"}

    place = pl.read_parquet(root / release.shard(wiki, 1, 2)).select("polygon_id", "osm_type", "osm_id")
    assert place.rows() == [("way/4", "way", 4)]
    article = pl.read_parquet(root / release.shard("texts/wikipedia/documents", 1, 2))
    assert article["title"].to_list() == ["Lac"]
    assert article["full_text"].to_list() == ["Un lac profond. Il est froid."]
    outline = pl.read_parquet(root / release.shard(SHAPES, 1, 2)).row(0, named=True)
    assert (outline["polygon_id"], outline["region"]) == ("way/4", "testland")


def test_a_pull_request_adds_to_the_newest_version_only(stored, growing, run, tmp_path):
    stored.publish(REPO, {"README.md": b"newer"})
    with pytest.raises(CannotRunError, match=r"^v9.1 is not the newest version") as old:
        run("grow", "--region", "testland", "--revision", "v9.1", "--work", tmp_path, "--propose")
    with pytest.raises(CannotRunError, match=r"^--propose does not work with --lost") as lost:
        run("grow", "--region", "testland", "--work", tmp_path, "--propose", "--lost")
    assert old.value.do == "Run it again with --revision main."
    assert lost.value.do == "Run it again without --propose. The files stay in the --work folder."
    assert growing == []


def test_the_pages_that_the_release_could_not_read_are_read_again_only_when_asked(
    stored, growing, run, tmp_path, monkeypatch
):
    pages = release.shard("texts/website/pages")
    files = {name: stored.read(REPO, name, "v9.1") for name in stored.files(REPO, "v9.1")}
    failed = pl.DataFrame({"field": "website", "url": [release.page(2), LOST_PAGE]}).with_columns(
        text_status=pl.Series(["fetch_error", "unsafe_url"])
    )
    known = pl.concat([pl.read_parquet(files[pages]), failed], how="diagonal")
    commit = stored.publish(REPO, {**files, pages: release.parquet(known)})
    pbf = tmp_path / "older.osm.pbf"
    pbf.write_bytes(release.extract_files({"x": [2, 3]})["x.osm.pbf"])
    options = ("--region", "testland", "--revision", commit, "--pbf", pbf)
    run("grow", *options, "--work", tmp_path / "new")
    assert growing == []

    def answers(url: str) -> web.Answer:
        found = web.Answer(200, {"content-type": "text/html"}, NEW.encode())
        return found if url == release.page(2) else web.Answer(404, {})

    monkeypatch.setattr(web, "Web", partial(web.Web, ask=answers))

    class Archive:
        def __init__(self, folder, urls):
            assert folder.name == "crawls"
            assert list(urls) == [LOST_PAGE]

        def page(self, url):
            assert url == LOST_PAGE
            return archive.Copy(url, "success", "Une page perdue.", None, "20210101000000", "CC-MAIN-2021-31")

    monkeypatch.setattr(grow_run, "CommonCrawl", Archive)
    printed = str(run("grow", *options, "--work", tmp_path / "lost", "--lost"))
    assert "copies: 1 success" in printed
    new = pl.concat(pl.read_parquet(file) for file in (tmp_path / "lost" / "out" / "data").rglob("*.parquet"))
    assert "Une page perdue." in set(new.filter(url=LOST_PAGE)["text"])
    assert new.filter(url=release.page(2)).height
    captured = pl.read_parquet(tmp_path / "lost" / "copies.parquet")["captured"]
    assert captured.to_list() == ["20210101000000"]

    def never(*_):
        raise AssertionError

    monkeypatch.setattr(grow_run, "CommonCrawl", never)  # no page is lost
    pbf.write_bytes(release.extract_files({"x": [2]})["x.osm.pbf"])
    assert "pages: 1 success" in str(run("grow", *options, "--work", tmp_path / "none", "--lost"))

    # All regions at once first, then a region finds its pages in the same folder and asks nobody.
    work = ("--work", tmp_path / "all")
    monkeypatch.setattr(grow_run, "CommonCrawl", Archive)
    assert "2 pages have a text now" in str(run("read-lost", "--revision", commit, *work))
    monkeypatch.setattr(web, "Web", partial(web.Web, ask=never))
    printed = str(run("grow", *options, *work, "--lost"))
    assert "pages: 1 success" in printed
    assert (tmp_path / "all" / "out").exists()
