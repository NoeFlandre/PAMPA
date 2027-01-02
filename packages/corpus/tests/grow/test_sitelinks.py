import gzip

from pampa_corpus.grow import sitelinks

ROWS = [
    r"(1,7,'enwiki','O\'Neill \"Lake\"'),(2,7,'frwikivoyage','Lac d\'Or (site)'),(3,8,'enwiki','Other')",
    r"(4,7,'arzwiki','x'),(5,7,'commonswiki','Lake'),(6,7,'frwikiquote','Lac'),(7,77,'dewiki','See')",
    r"(8,9,'dewiki','A\\B')",
]
LINES = "\n".join(["-- a comment", *(f"INSERT INTO `links` VALUES {row};" for row in ROWS)])  # noqa: S608


def test_the_articles_of_the_entities_asked_for(tmp_path, steps):
    dump = tmp_path / "links.sql.gz"
    dump.write_bytes(gzip.compress(LINES.encode()))
    found = sitelinks.articles(["Q7", "Q9"], dump)
    assert found.rows() == [
        ("Q7", "wikipedia", "en", 'O\'Neill "Lake"'),
        ("Q7", "wikivoyage", "fr", "Lac d'Or (site)"),
        ("Q9", "wikipedia", "de", "A\\B"),
    ]
    assert steps() == {"lines of the links of Wikidata read: started"}
    assert sitelinks.articles([], dump).is_empty()


def test_the_address_of_an_article():
    assert sitelinks.address("wikipedia", "fr", "Forêt d'Orient") == (
        "https://fr.wikipedia.org/wiki/For%C3%AAt_d%27Orient"
    )


def test_the_dump_is_checked(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(sitelinks.pinned, "fetch", lambda *given: asked.append(given) or tmp_path / "dump")
    assert sitelinks.fetch(tmp_path) == tmp_path / "dump"
    assert asked == [(sitelinks.DUMP, sitelinks.CHECKSUM, tmp_path)]
