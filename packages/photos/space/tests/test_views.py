from html import unescape
from urllib.parse import parse_qs, urlsplit

import pytest

from explorer_base import headers
from photos_explorer import views
from photos_explorer.corpus import Corpus

REVISION = "abc1234def"


@pytest.fixture
def corpus(sample):
    return Corpus(sample)


def test_a_card_shows_the_thumbnail_both_captions_and_the_credit(corpus):
    row = corpus.sentences.row(0, named=True)
    html = views.card(row, "thumbs/0?a&b", REVISION)
    assert 'src="thumbs/0?a&amp;b"' in html
    assert "Gemma 4 E4B" in html
    assert "LFM3-VL 2B" in html
    assert "A river. Trees." in html
    assert "Water and trees on the banks." in html
    assert "Flickr" in html
    assert "CC BY 2.0" in html
    assert "Author on Flickr" in html


def test_a_card_links_the_licence_and_the_photo_page(corpus):
    html = views.card(corpus.sentences.row(0, named=True), "x", REVISION)
    assert 'href="https://creativecommons.org/licenses/by/2.0/"' in html
    assert 'href="https://example.org/0"' in html


def test_a_card_escapes_the_caption_and_the_credit(corpus):
    row = corpus.sentences.row(3, named=True)
    html = views.card(row, "x", REVISION)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "A &lt;b&gt;, via X" in html


def test_a_link_that_is_not_web_is_not_kept(corpus):
    row = corpus.sentences.row(0, named=True) | {"page": "javascript:alert(1)"}
    assert "javascript:" not in views.card(row, "x", REVISION)


def test_the_headers_count_in_the_same_words_as_the_corpus(corpus):
    header = views.cell_header({"relevant": 20, "sampled": 3, "flickr": 10, "mapillary": 10}, 2)
    assert "20 photos in this cell" in header
    assert "Flickr 10" in header
    assert "Showing 2 of the 3 sampled here" in header
    assert "1 closest photo" in headers.results_header("beach", 1, 1, views.WORDS)
    assert "beach" in headers.results_header("beach", 1, 1, views.WORDS)
    assert "1 place that read alike" in headers.similar_header({"relevant": 2}, 1, views.WORDS)
    assert "vs" in headers.compare_header("a", "b", 3, views.WORDS)


def test_columns_are_two_blocks():
    assert headers.columns("L", "R") == '<div class="gx-columns"><div>L</div><div>R</div></div>'


def test_cards_are_listed_or_replaced_by_a_message_in_plain_text():
    assert (
        headers.cards(["<article>1</article>"], "none") == '<div class="gx-cards"><article>1</article></div>'
    )
    assert headers.cards([], "none <here>") == '<p class="gx-empty">none &lt;here&gt;</p>'


def test_a_card_opens_a_report_that_names_its_photo(corpus):
    html = views.card(corpus.sentences.row(0, named=True), "x", REVISION)
    address = urlsplit(unescape(html.split('class="gx-report" href="')[1].split('"')[0]))
    form = {key: value for key, [value] in parse_qs(address.query).items()}
    assert address.path == "/datasets/NoeFlandre/PAMPA-Photos/discussions/new"
    assert form["title"] == "Wrong photo: flickr 0"
    assert "`flickr 0`" in form["description"]
    assert "`abc1234`" in form["description"]
    assert form["description"].endswith("\n\n    https://example.org/0")
