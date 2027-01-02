import pytest

from pampa_corpus.grow.page import decoded, main_text

URL = "https://example.org"
PAGE = """<html><head><title>Un lac</title></head><body><nav><a href="/">Accueil</a></nav><article>
<h1>Le lac</h1><p>Un grand lac entouré de forêts, où vivent des castors et des loutres depuis longtemps.</p>
<table><tr><td>Altitude</td><td>1 600 m</td></tr></table></article>
<div id="comments"><p class="comment">Très belle balade, merci pour le partage de vos photos.</p></div>
</body></html>"""


def test_the_main_text_keeps_the_tables_and_leaves_the_menus_and_the_comments():
    text = main_text(PAGE.encode(), url=URL)
    assert "Un grand lac entouré de forêts" in text
    assert "1 600 m" in text
    assert "Accueil" not in text
    assert "belle balade" not in text


def test_a_page_without_text_is_empty():
    assert main_text(b"<html><body></body></html>", url=URL) == ""
    assert main_text(b"", url=URL) == ""


@pytest.mark.parametrize(
    ("content", "content_type"),
    [
        ("forêt".encode(), ""),
        ("forêt".encode("cp1252"), "text/html; charset=ISO-8859-1"),
        ("forêt".encode(), "text/html; charset=ISO-8859-1"),  # it says so and is wrong
        ('<meta charset="latin1">forêt'.encode("cp1252"), "text/html"),
        ('<meta charset="latin1">forêt'.encode(), "text/html"),
        ("forêt".encode("utf-16"), ""),
    ],
)
def test_the_encoding_is_the_declared_one_unless_the_page_is_valid_utf_8(content, content_type):
    assert decoded(content, content_type, URL).endswith("forêt")


def test_an_encoding_of_several_bytes_is_believed():
    # These bytes are valid UTF-8 too, for other characters.
    assert decoded("专业".encode("gbk"), "text/html; charset=gb2312", URL) == "专业"


def test_the_header_of_the_page_gives_its_encoding_to_the_main_text():
    text = main_text(PAGE.encode("cp1251", "ignore"), url=URL, content_type="text/html; charset=windows-1251")
    assert text == main_text(PAGE.encode("cp1251", "ignore").decode("cp1251").encode(), url=URL)
