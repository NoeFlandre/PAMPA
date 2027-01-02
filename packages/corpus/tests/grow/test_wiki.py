import json

import polars as pl
import pytest

from pampa_corpus import hub
from pampa_corpus.grow import stored, wiki
from pampa_corpus.grow.web import Answer, Web

ENTITY = "https://www.wikidata.org/wiki/Special:EntityData/{}.json"
LAKE = "https://ca.wikipedia.org/wiki/Estany"
RELEASE = hub.Revision("v9.0")


def _entity(*urls: str) -> Answer:
    links = {str(i): {"site": "x", "title": "x", "url": url} for i, url in enumerate(urls)}
    content = {"entities": {"Q1": {"sitelinks": links or []}}}
    return Answer(200, {"content-type": "application/json"}, json.dumps(content).encode())


def _article(page: int, text: str = "Un estany.", revision: int = 7) -> Answer:
    body = f"""<html><script>{{"wgArticleId":{page},"wgRevisionId":{revision}}}</script><body>
    <div id="mw-content-text"><div class="mw-parser-output"><p>{text}</p></div></div></body></html>"""
    return Answer(200, {"content-type": "text/html; charset=UTF-8"}, body.encode())


@pytest.fixture
def read(monkeypatch, tmp_path):
    """The links and the sections of polygons with some tags, given the sites and the release's documents."""

    def _read(tags, answers, documents=()):
        columns = ["project", "wikidata", "language", "title", "page_id"]
        schema = {name: pl.Int64 if name == "page_id" else pl.String for name in columns}
        known = pl.DataFrame(list(documents), schema=schema, orient="row")
        monkeypatch.setattr(
            stored,
            "read",
            lambda _rev, _folders, names, where: pl.DataFrame(known.to_arrow().filter(where)).select(names),
        )
        polygons = pl.DataFrame(
            {
                "osm_type": ["way"] * len(tags),
                "osm_id": range(1, len(tags) + 1),
                "tags": [json.dumps(some) for some in tags],
            }
        )
        web = Web(gap_s=0, ask=lambda url: answers.get(url, Answer(404, {})), hosts=lambda _: ["8.8.8.8"])
        links, sections = wiki.articles(polygons, RELEASE, web, tmp_path)
        assert set(links["doc_key"]) == set(sections["document_id"])
        return links.sort("doc_key", "polygon_id").rows(), sections

    return _read


def test_the_articles_of_an_entity_are_those_of_the_languages_that_are_split(read):
    voyage, unsplit = "https://fr.wikivoyage.org/wiki/Lac", "https://oc.wikipedia.org/wiki/Lac"
    others = (unsplit, "https://commons.wikimedia.org/wiki/Lac")
    answers = {ENTITY.format("Q1"): _entity(LAKE, voyage, *others), LAKE: _article(5), voyage: _article(6)}
    answers |= dict.fromkeys(others, _article(8))
    links, sections = read([{"wikidata": "Q1"}, {"wikidata": "Q1; Q2", "wikipedia": "ca:Other"}], answers)
    assert links == [
        ("Q1:wikipedia:ca:5:7", "way/1"),
        ("Q1:wikipedia:ca:5:7", "way/2"),
        ("Q1:wikivoyage:fr:6:7", "way/1"),
        ("Q1:wikivoyage:fr:6:7", "way/2"),
    ]
    assert sections.filter(project="wikipedia").rows(named=True) == [
        {
            "document_id": "Q1:wikipedia:ca:5:7",
            "wikidata": "Q1",
            "project": "wikipedia",
            "language": "ca",
            "page_id": 5,
            "revision_id": 7,
            "section_index": 0,
            "heading": "",
            "level": 0,
            "text": "Un estany.",
            "page_url": LAKE,
        }
    ]


def test_a_polygon_without_an_entity_is_read_by_its_wikipedia_tag(read):
    tags = [
        {"wikipedia": "ca:Estany d'or"},
        {"wikipedia:fr": "Lac; https://fr.wikipedia.org/wiki/For%C3%AAt_a"},
    ]
    answers = {
        "https://ca.wikipedia.org/wiki/Estany_d%27or": _article(1),
        "https://fr.wikipedia.org/wiki/Lac": _article(2),
        "https://fr.wikipedia.org/wiki/For%C3%AAt_a": _article(3),
    }
    links, _ = read(tags, answers)
    assert links == [
        ("osm:wikipedia:ca:1:7", "way/1"),
        ("osm:wikipedia:fr:2:7", "way/2"),
        ("osm:wikipedia:fr:3:7", "way/2"),
    ]


def test_an_article_under_two_names_is_one_document_and_keeps_its_entity(read):
    other = "https://ca.wikipedia.org/wiki/Altre"
    answers = {ENTITY.format("Q1"): _entity(LAKE), LAKE: _article(5), other: _article(5, revision=8)}
    links, sections = read([{"wikipedia": "ca:Altre"}, {"wikidata": "Q1"}], answers)
    assert links == [("Q1:wikipedia:ca:5:7", "way/1"), ("Q1:wikipedia:ca:5:7", "way/2")]
    assert sections.height == 1


def test_what_the_release_has_is_not_read_again(read):
    known = [
        ("wikipedia", "Q1", "fr", "Lac", 1),
        ("wikipedia", None, "ca", "Estany", 5),
        ("wikivoyage", "Q9", "es", "Lago", 9),
    ]
    tags = [
        {"wikidata": "Q1"},
        {"wikipedia": "ca:Estany"},
        {"wikipedia": "ca:Redirect"},
        {"wikipedia": "es:Lago"},
    ]
    answers = {
        ENTITY.format("Q1"): _entity(LAKE),
        "https://ca.wikipedia.org/wiki/Redirect": _article(5),  # the known article, under another name
        "https://es.wikipedia.org/wiki/Lago": _article(9),  # on Wikipedia, not the known one of Wikivoyage
    }
    assert read(tags, answers, known)[0] == [("osm:wikipedia:es:9:7", "way/4")]


@pytest.mark.parametrize(
    ("entity", "page"),
    [
        (Answer(404, {}), _article(5)),
        (Answer(200, {"content-type": "application/json"}, b"[]"), _article(5)),
        (Answer(200, {"content-type": "application/json"}, b'{"entities": {}}'), _article(5)),
        (_entity(), _article(5)),
        (_entity(LAKE), Answer(500, {})),
        (_entity(LAKE), _article(5, text="")),
        (_entity(LAKE), _article(0)),
    ],
)
def test_what_cannot_be_read_gives_no_document(read, entity, page):
    links, sections = read([{"wikidata": "Q1"}], {ENTITY.format("Q1"): entity, LAKE: page})
    assert links == []
    assert sections.is_empty()


@pytest.mark.parametrize(
    ("answer", "status", "reason", "urls"),
    [
        (_entity(LAKE), "success", None, [LAKE]),
        (Answer(404, {}), "fetch_error", "http_404", None),
        (Answer(200, {"content-type": "application/json"}, b"[]"), "fetch_error", "not an entity", None),
    ],
)
def test_reading_an_entity_says_what_was_found_or_why_nothing_was(answer, status, reason, urls):
    url = ENTITY.format("Q1")
    sites = {url: answer}
    web = Web(gap_s=0, ask=lambda asked: sites.get(asked, Answer(404, {})), hosts=lambda _: ["8.8.8.8"])
    assert wiki.read_entity(web, url) == wiki.Entity(url, status, reason, urls)
