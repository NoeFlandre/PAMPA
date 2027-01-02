"""What is left to read for the new places: the pages and the articles that the release does not have."""

import polars as pl
import pytest
import release
from rehearsal.in_process import hugging_face

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import gained, listed, sitelinks

__all__ = ["hugging_face"]

KNOWN, FAILED, NEW = "https://known.org", "https://failed.org", "https://new.org"
WIKIPEDIA = {
    "document_id": ["a", "b"],
    "project": "wikipedia",
    "wikidata": ["Q1", "Q5"],
    "language": "fr",
    "title": ["Lac", "Étang"],
}


@pytest.fixture
def rev(hugging_face):
    """A release with some texts of the places, and a newer version that has none."""
    pages = pl.DataFrame(
        {"url": [KNOWN, KNOWN, FAILED], "text_status": ["success", "success", "fetch_error"]}
    )
    documents = pl.DataFrame(WIKIPEDIA)
    files = {
        release.shard("texts/website/pages"): release.parquet(pages.with_columns(text=pl.lit("Un bois."))),
        release.shard("texts/wikipedia/documents"): release.parquet(
            documents.with_columns(full_text=pl.lit("x"))
        ),
        release.shard("texts/wikivoyage/documents"): release.parquet(
            documents.clear().with_columns(full_text=None)
        ),
    }
    empty = {name: release.parquet(pl.read_parquet(content).clear()) for name, content in files.items()}
    hugging_face.publish(REPO, files, tags=("v9.0",))
    hugging_face.publish(REPO, empty)
    return hub.revision_of(REPO, "v9.0")


def test_a_page_that_the_release_tried_is_not_new_and_one_it_read_is_known(rev):
    links = pl.DataFrame(
        {
            "doc_key": [NEW, NEW, NEW, KNOWN, FAILED],
            "polygon_id": ["way/2", "way/1", "way/2", "way/1", "way/3"],
        }
    )
    new, known = listed.pages(links, rev)
    assert new.rows(named=True) == [{"url": NEW, "polygon_ids": ["way/1", "way/2"]}]
    assert known.rows(named=True) == [{"doc_key": KNOWN, "polygon_id": "way/1"}]


@pytest.fixture
def links(monkeypatch):
    """The links of Wikidata: the entities that were asked for, and the article of each."""
    asked = []

    def articles(wikidata, dump):
        asked.append((wikidata, dump))
        rows = [(qid, "wikivoyage", "de", f"See {qid}") for qid in sorted(wikidata)]
        return pl.DataFrame(rows, schema=sitelinks.SCHEMA, orient="row")

    monkeypatch.setattr(sitelinks, "articles", articles)
    return asked


NAMES = {"polygon_id": pl.String, "wikidata": pl.String, "language": pl.String, "title": pl.String}


def test_an_article_comes_from_the_entity_of_a_place_or_else_from_its_wikipedia_tag(rev, links, tmp_path):
    names = pl.DataFrame(
        [
            ("way/1", "Q1", None, None),  # the release has its article
            ("way/2", "Q9", "fr", "Mare"),  # its entity counts, not its tag
            ("way/3", None, "fr", "Forêt"),
            ("way/4", None, "fr", "Étang"),  # the release has it
            ("way/5", None, "oc", "Lac"),  # no model splits this language
        ],
        schema=NAMES,
        orient="row",
    )
    new, known = listed.articles(names, rev, tmp_path)
    assert links == [({"Q9"}, tmp_path)]
    assert new.rows(named=True) == [
        {
            "project": project,
            "language": language,
            "title": title,
            "wikidata": wikidata,
            "polygon_ids": [place],
            "url": url,
        }
        for project, language, title, wikidata, place, url in (
            ("wikipedia", "fr", "Forêt", None, "way/3", "https://fr.wikipedia.org/wiki/For%C3%AAt"),
            ("wikivoyage", "de", "See Q9", "Q9", "way/2", "https://de.wikivoyage.org/wiki/See_Q9"),
        )
    ]
    assert sorted(known.select("document_id", "polygon_id").rows()) == [("a", "way/1"), ("b", "way/4")]


def test_places_whose_articles_are_all_known_leave_an_empty_list_of_addresses(rev, links, tmp_path):
    names = pl.DataFrame([("way/1", "Q1", None, None)], schema=NAMES, orient="row")
    new, _ = listed.articles(names, rev, tmp_path)
    assert new.is_empty()
    assert new.schema["url"] == pl.String


def test_the_lists_are_made_for_the_version_asked_for_and_can_be_made_again(
    rev, links, monkeypatch, tmp_path
):
    folder, out, work = tmp_path / "gained", tmp_path / "more" / "listed", tmp_path / "work"
    tables = {
        gained.PAGES: pl.DataFrame({"doc_key": [KNOWN], "polygon_id": ["way/1"]}),
        gained.ARTICLES: pl.DataFrame([("way/2", "Q9", None, None)], schema=NAMES, orient="row"),
        gained.POLYGONS: pl.DataFrame({"polygon_id": ["way/1", "way/2", "way/3"]}),
    }
    for name, table in tables.items():
        (folder / name).mkdir(parents=True)
        table.write_parquet(folder / name / "x.parquet")
    monkeypatch.setattr(sitelinks, "fetch", lambda given: given / "dump")
    for _ in range(2):
        assert listed.write(folder, "v9.0", out, work) == {
            "places gained": 3,
            "places that name a text": 2,
            "places with a text of the release": 1,
            "pages to read": 0,
            "articles to read": 1,
        }
    assert links[0] == ({"Q9"}, work / "dump")
