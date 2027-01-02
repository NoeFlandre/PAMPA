"""The new rows of ``texts/`` and ``polygons/``: what each column holds, and in which order."""

import hashlib
import json

import polars as pl
import pyarrow.parquet as pq
import pytest
import release
import shapely
from rehearsal.in_process import hugging_face

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.build.write import SHAPE_ROW_GROUP
from pampa_corpus.grow import tables

__all__ = ["hugging_face"]

OAK = "https://fr.wikipedia.org/wiki/Ch%C3%AAne_vert"
PARK = "https://zh-min-nan.wikivoyage.org/wiki/Park/wiki/Two"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _section(document: str, index: int, heading: str | None, text: str) -> dict[str, object]:
    wikipedia = document == "b"
    return {
        "document_id": document,
        "wikidata": "Q1" if wikipedia else None,
        "project": "wikipedia" if wikipedia else "wikivoyage",
        "language": "fr" if wikipedia else "zh-min-nan",
        "page_id": 5 if wikipedia else 6,
        "revision_id": 70 if wikipedia else 80,
        "section_index": index,
        "heading": heading,
        "text": text,
        "page_url": OAK if wikipedia else PARK,
    }


@pytest.fixture
def read():
    """The sections of two articles, as ``wiki.articles`` gives them but out of order."""
    return pl.DataFrame(
        [
            _section("b", 1, "Usage", "Du bois dur."),
            _section("a", 0, "", "Trees."),
            _section("b", 0, "", "Un grand arbre."),
        ]
    )


def test_an_article_is_stored_whole_with_its_size_and_where_it_comes_from(read, monkeypatch):
    monkeypatch.setattr("time.time", lambda: 1_798_894_805.0)
    park, oak = tables.documents(read).rows(named=True)
    assert oak == {
        "document_id": "b",
        "wikidata": "Q1",
        "project": "wikipedia",
        "language": "fr",
        "page_id": 5,
        "revision_id": 70,
        "page_url": OAK,
        "full_text": "Un grand arbre. Du bois dur.",
        "url": OAK,
        "title": "Chêne vert",
        "full_text_format": "plain_text",
        "retrieved_at": "2027-01-02T13:00:05Z",
        "source_api": "page",
        "fetch_status": "ok",
        "attribution": 'Text from Wikipedia article "Chêne vert" (fr.wikipedia.org), contributors, '
        "revision 70, CC BY-SA.",
        "content_hash": _sha("Un grand arbre. Du bois dur."),
        "article_length_chars": 28,
        "article_length_words": 6,
        "article_length_tokens_estimate": 7,
        "site": "frwiki",
        "license": "CC BY-SA 4.0",
    }
    assert (park["title"], park["site"]) == ("Park/wiki/Two", "zh_min_nanwikivoyage")


def test_articles_come_in_the_order_of_their_ids(read):
    many = pl.concat(
        [read.filter(document_id="a").with_columns(document_id=pl.lit(f"{i:02d}")) for i in range(40)]
    )
    assert tables.documents(many.reverse())["document_id"].to_list() == [f"{i:02d}" for i in range(40)]


def test_a_section_has_an_id_made_of_its_article_its_place_and_its_heading(read):
    made = tables.sections(read)
    assert made.select(read.columns).equals(read)
    assert made.drop(read.columns).row(0, named=True) == {
        "section_id": _sha("b\x1f1\x1fUsage"),
        "content_hash": _sha("Du bois dur."),
        "text_length_chars": 12,
        "text_length_words": 3,
        "text_length_tokens_estimate": 3,
        "site": "frwiki",
        "license": "CC BY-SA 4.0",
    }


def test_without_an_article_the_columns_keep_their_types(read):
    for make in (tables.documents, tables.sections):
        assert make(read.clear()).schema == make(read).schema


def test_a_page_has_a_row_for_each_tag_that_names_it_and_the_language_of_its_sentences():
    tags = [
        {"website": "https://b.org", "contact:website": "https://b.org"},
        {"website": "https://b.org"},
        {"contact:website": "https://a.org"},
        {"website": "https://unread.org"},
    ]
    polygons = pl.DataFrame({"tags": [json.dumps(some) for some in tags]})
    read = pl.DataFrame({"url": ["https://b.org", "https://a.org"], "text": ["Un bois.", "42"]})
    sentences = pl.DataFrame(
        {
            "url": ["https://b.org", "https://b.org", "https://b.org"],
            "language": ["fra_Latn", "fra_Latn", "eng_Latn"],
            "source": ["website", "website", "wikipedia"],
        }
    )
    assert tables.pages(polygons, read, sentences).rows(named=True) == [
        {"url": url, "field": field, "text": text, "text_status": "success", "language": language}
        for url, field, text, language in (
            ("https://a.org", "contact_website", "42", None),
            ("https://b.org", "contact_website", "Un bois.", "fra_Latn"),
            ("https://b.org", "website", "Un bois.", "fra_Latn"),
        )
    ]


def test_the_links_of_the_addresses_are_in_order_of_address_then_place():
    links = pl.DataFrame(
        {"doc_key": ["b", "a", "a", "a"], "polygon_id": ["way/1", "way/3", "way/2", "way/2"]}
    )
    assert tables.website_links(links).rows() == [("way/2", "a"), ("way/3", "a"), ("way/1", "b")]


def test_the_links_of_the_articles_are_in_order_of_place_then_article(read):
    links = pl.DataFrame({"doc_key": ["b", "a", "b"], "polygon_id": ["way/2", "way/2", "relation/1"]})
    made = tables.of_articles(links, read, "testland")
    assert list(made) == [
        "texts/osm/wiki_links",
        "texts/wikipedia/documents",
        "texts/wikipedia/sections",
        "texts/wikivoyage/documents",
        "texts/wikivoyage/sections",
    ]
    names = ("polygon_id", "document_id", "osm_type", "osm_id", "region", "source_pbf", "page_id")
    where = ("testland", "testland-latest.osm.pbf")
    assert made["texts/osm/wiki_links"].select(names).rows() == [
        ("relation/1", "b", "relation", 1, *where, 5),
        ("way/2", "a", "way", 2, *where, 6),
        ("way/2", "b", "way", 2, *where, 5),
    ]


LINKS, SHAPES = "texts/osm/website_links", tables.SHAPES


@pytest.fixture
def rev(hugging_face):
    """A release whose files of a table differ in their columns, and a newer one that has other tables."""
    square = shapely.to_wkb(shapely.multipolygons([shapely.box(0, 0, 1, 1)]))
    first = pl.DataFrame(
        {"polygon_id": ["way/1"], "checked": [1], "url": ["a"]}, schema_overrides={"checked": pl.Int32}
    )
    files = {
        release.shard(LINKS, 0, 2): release.parquet(first),
        release.shard(LINKS, 1, 2): release.parquet(first.drop("checked")),
        release.shard(SHAPES): release.parquet(pl.DataFrame({"polygon_id": ["way/1"], "geometry": [square]})),
    }
    hugging_face.publish(REPO, files, tags=("v9.0",))
    hugging_face.publish(REPO, {release.shard(LINKS): release.parquet(first.select("url"))})
    return hub.revision_of(REPO, "v9.0")


def test_new_rows_get_the_columns_of_the_release_that_they_join(rev, tmp_path):
    rows = pl.DataFrame({"url": ["b"], "more": [1], "polygon_id": ["way/2"]})
    (file,) = tables.write({LINKS: rows, "texts/osm/none": rows, SHAPES: rows.clear()}, rev, tmp_path)
    assert file == tmp_path / release.shard(LINKS, 2, 3)
    made = pl.read_parquet(file)
    assert made.rows(named=True) == [{"polygon_id": "way/2", "checked": None, "url": "b"}]
    assert made.schema["checked"] == pl.Int32


def test_new_polygons_are_written_as_the_build_writes_them(rev, tmp_path):
    count = SHAPE_ROW_GROUP + 1
    ids = pl.Series([f"way/{i}" for i in range(count)])
    rows = pl.DataFrame({"polygon_id": ids}).with_columns(
        geometry=pl.lit(shapely.to_wkb(shapely.box(0, 0, 2, 2)))
    )
    for _ in range(2):  # a run that starts again replaces the file
        (file,) = tables.write({SHAPES: rows}, rev, tmp_path / "out")
    assert [path for path in (tmp_path / "out").rglob("*") if path.is_file()] == [file]
    assert [path.name for path in file.parent.iterdir()] == [file.name]
    footer = pq.read_metadata(file)
    assert json.loads(footer.metadata[b"geo"])["primary_column"] == "geometry"
    assert [footer.row_group(i).num_rows for i in range(footer.num_row_groups)] == [SHAPE_ROW_GROUP, 1]
    made = pl.read_parquet(file)
    assert made["polygon_id"].equals(ids.rename("polygon_id"))
    assert shapely.get_type_id(shapely.from_wkb(made["geometry"][0])) == shapely.GeometryType.MULTIPOLYGON
