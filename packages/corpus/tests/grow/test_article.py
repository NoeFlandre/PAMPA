from pampa_corpus.grow.article import Section, article

PAGE = """<html><head><script>RLCONF={{"wgArticleId":{page},"wgRevisionId":34,"wgCurRevisionId":56}};
</script></head>
<body><h1>Lac</h1><div class="mw-indicators"><div class="mw-parser-output">Badge</div></div>
<div id="mw-content-text"><div class="mw-content-ltr mw-parser-output" lang="fr">{body}</div>
<div class="printfooter">Pied</div></div></body></html>"""

BODY = """
<style>.x{color:red}</style><p>Le <b>lac</b>, <!-- note --> est&nbsp;grand<sup>[1]</sup>.<br>Il gèle.</p>
<table><tr><td>Altitude</td></tr></table> {{coord|1}}
<div class="mw-heading"><h2 id="a">Faune <i>et</i> flore</h2><span>[<a>modifier</a>]</span></div>
<ul><li>Truites</li><li>Pins</li></ul>
<h3>Vide</h3>
<h4>Oiseaux<sup>2</sup></h4>e\u0301tourneaux
<h2>References</h2><p>Un livre</p>
<h2>Accès</h2><p>À pied</p>
"""


def _article(body: str, page: int = 12):
    return article(PAGE.format(page=page, body=body).encode())


def test_an_article_gives_its_ids_and_its_sections():
    found = _article(BODY)
    assert found is not None
    assert (found.page_id, found.revision_id) == (12, 34)
    assert found.sections == [
        Section(0, "", 0, "Le lac , est grand . Il gèle."),
        Section(1, "Faune et flore", 2, "[ modifier ] Truites Pins"),
        Section(3, "Oiseaux", 4, "\u00e9tourneaux"),
        Section(5, "Accès", 2, "À pied"),
    ]


def test_a_page_that_is_not_an_article_gives_none():
    assert article(b"") is None
    assert article(b"<!-- nothing -->") is None
    assert _article(BODY, page=0) is None
    assert article(b"<html><body><p>Error</p></body></html>") is None
    assert article(b'<html><script>{"wgArticleId":1,"wgRevisionId":2}</script><p>No text</p></html>') is None


def test_an_article_without_text_has_no_section():
    found = _article("<table><tr><td>1</td></tr></table>")
    assert found is not None
    assert found.sections == []
