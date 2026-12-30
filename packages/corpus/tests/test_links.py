"""The places of each text (``texts/osm``) have the ids of ``polygons/shapes``."""

import polars as pl

from pampa_corpus import links

ARTICLES = pl.DataFrame(
    {
        "polygon_id": ["a-latest:way:74", "a-latest:relation:31", "a-latest:relation:74283118"],
        "document_id": ["d1", "d2", "d3"],
        "osm_type": ["way", "relation", "relation"],  # the last one is wrong in the published table
        "osm_id": [74, 31, 74283118],
        "region": ["a", "a", "a"],
    }
)
CARRIED = pl.DataFrame(
    {
        "source": ["website", "website", "wikipedia"],
        "url": ["https://gone.org", "https://gone.org", "https://fr.wikipedia.org"],
        "polygon_ids": [["way/1", "way/2"], ["way/1", "way/2"], ["way/3"]],
    }
)


def test_the_links_of_articles_get_the_ids_of_openstreetmap():
    fixed = links.articles(ARTICLES)
    assert fixed.columns == ARTICLES.columns
    assert fixed.select("polygon_id", "osm_type", "osm_id").rows() == [
        ("way/37", "way", 37),
        ("relation/15", "relation", 15),
        ("way/37141559", "way", 37141559),
    ]
    assert fixed.select("document_id", "region").equals(ARTICLES.select("document_id", "region"))


def test_a_real_id_is_never_halved_again():
    fixed = links.articles(ARTICLES)
    assert links.articles(fixed).equals(fixed)


def test_a_table_can_hold_both_forms():
    old, new = ARTICLES.head(1), links.articles(ARTICLES.tail(1))
    assert links.articles(pl.concat([old, new]))["polygon_id"].to_list() == ["way/37", "way/37141559"]


def test_the_descriptions_get_the_same_key():
    tags = pl.DataFrame({"osm_type": ["way", "relation"], "osm_id": [1, 2], "original_text": ["a", "b"]})
    keyed = links.descriptions(tags)
    assert keyed["polygon_id"].to_list() == ["way/1", "relation/2"]
    assert keyed.drop("polygon_id").equals(tags)
    assert links.descriptions(keyed).equals(keyed)


def test_every_address_has_its_places_also_when_only_the_release_knows_them():
    tagged = pl.DataFrame({"doc_key": ["https://b.org", "https://a.org"], "polygon_id": ["way/7", "way/9"]})
    assert links.websites(tagged, CARRIED).rows() == [
        ("way/9", "https://a.org"),
        ("way/7", "https://b.org"),
        ("way/1", "https://gone.org"),
        ("way/2", "https://gone.org"),
    ]
