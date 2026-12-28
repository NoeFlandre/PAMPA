from html import unescape
from urllib.parse import parse_qs, quote, urlsplit

import pytest

from corpus_explorer import views
from explorer_base import headers

REVISION = "abc1234def"
ROW = {
    "id": "5f1c",
    "text": "Un parc <urbain>.",
    "text_en": "An urban park.",
    "translation": "nllb",
    "language": "fra_Latn",
    "source": "osm_description",
    "url": "https://www.openstreetmap.org/way/1",
    "name": "Parc & jardin",
    "osm_tag": "leisure=park",
}


def test_a_card_escapes_the_text_and_shows_the_translation_and_its_origin():
    html = views.card(ROW, REVISION)
    assert "Un parc &lt;urbain&gt;." in html
    assert '<p class="gx-en">An urban park.</p>' in html
    assert "OSM description" in html
    assert "French" in html
    assert "Parc &amp; jardin · leisure=park" in html
    assert 'href="https://www.openstreetmap.org/way/1"' in html
    assert "gx-score" not in html


def test_a_card_hides_a_translation_that_is_the_text_and_unsafe_links():
    html = views.card(
        {**ROW, "translation": "original", "url": "javascript:alert(1)", "name": None, "score": 0.8312},
        REVISION,
    )
    assert "gx-en" not in html
    assert "javascript" not in html
    assert "Parc" not in html
    assert '<span class="gx-score">0.83</span>' in html


def test_a_card_names_the_language_of_its_text_to_screen_readers():
    assert '<p class="gx-text" lang="fr">' in views.card(ROW, REVISION)
    assert '<p class="gx-text" lang="zh-Hans">' in views.card({**ROW, "language": "zho_Hans"}, REVISION)
    assert '<p class="gx-text" lang="und-Zzzz">' in views.card({**ROW, "language": "und_Zzzz"}, REVISION)


def test_a_link_works_when_the_address_has_no_http():
    assert views.web_address("Https://x.org/a") == "Https://x.org/a"
    assert views.web_address("www.x.org/a") == "http://www.x.org/a"


def test_language_names_fall_back_to_the_code():
    assert views.language_name("eng_Latn") == "English"
    assert views.language_name("qqq_Zzzz") == "qqq_Zzzz"


def test_headers_count_in_plain_words():
    info = {"relevant": 1204, "website": 1200, "osm_description": 4, "wikipedia": 0, "wikivoyage": 0}
    head = views.cell_header(info, 1)
    assert "1,204 relevant sentences in this cell" in head
    assert "Website 1,200 · OSM description 4" in head
    assert "Wikipedia" not in head
    assert "Showing 1 sentence of the sample" in head
    assert "“&lt;b&gt;”" in headers.results_header("<b>", 2, 1, views.WORDS)
    assert "2 closest sentences in 1 place" in headers.results_header("<b>", 2, 1, views.WORDS)


def test_comparison_and_similar_places_headers():
    head = headers.compare_header("<forest>", "farmland", 3, views.WORDS)
    assert "“&lt;forest&gt;”" in head
    assert "gx-second" in head
    assert "3 places matched either" in head
    assert "the closest sentences to each" in head
    assert "2 places that read alike" in headers.similar_header({"relevant": 1}, 2, views.WORDS)
    assert "1 sentence)" in headers.similar_header({"relevant": 1}, 2, views.WORDS)


def reported(html: str) -> tuple[str, dict[str, str]]:
    """The page that the report link of a card opens, and what it fills in."""
    address = urlsplit(unescape(html.split('class="gx-report" href="')[1].split('"', maxsplit=1)[0]))
    return address.netloc + address.path, {key: value for key, [value] in parse_qs(address.query).items()}


def test_a_card_opens_a_report_that_names_its_sentence():
    page, form = reported(views.card(ROW, REVISION))
    assert page == "huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/discussions/new"
    assert form["title"] == "Wrong sentence: 5f1c"
    assert form["description"].startswith("**What is wrong?**")
    assert "`5f1c`" in form["description"]
    assert "`abc1234`" in form["description"]
    assert form["description"].endswith("\n\n    Un parc <urbain>.")


def test_a_report_writes_the_text_as_one_line_of_code_so_nothing_in_it_acts():
    text = "@someone\n\n![x](https://example.org/x.png)"
    _, form = reported(views.card({**ROW, "text": text}, REVISION))
    assert form["description"].endswith("\n\n    @someone ![x](https://example.org/x.png)")


@pytest.mark.parametrize("letter", ["a", "あ", "🌍"])
def test_the_address_of_a_report_stays_short_enough_for_the_sign_in_page(letter):
    html = views.card({**ROW, "id": "f" * 64, "text": letter * 5_000}, REVISION)
    address = unescape(html.split('class="gx-report" href="')[1].split('"')[0])
    assert len(quote(address, safe="")) < 5_000  # refused somewhere between 5,000 and 8,300
