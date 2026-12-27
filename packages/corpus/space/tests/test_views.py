from corpus_explorer import views
from explorer_base import headers

ROW = {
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
    html = views.card(ROW)
    assert "Un parc &lt;urbain&gt;." in html
    assert '<p class="gx-en">An urban park.</p>' in html
    assert "OSM description" in html
    assert "French" in html
    assert "Parc &amp; jardin · leisure=park" in html
    assert 'href="https://www.openstreetmap.org/way/1"' in html
    assert "gx-score" not in html


def test_a_card_hides_a_translation_that_is_the_text_and_unsafe_links():
    html = views.card(
        {**ROW, "translation": "original", "url": "javascript:alert(1)", "name": None, "score": 0.8312}
    )
    assert "gx-en" not in html
    assert "javascript" not in html
    assert "Parc" not in html
    assert '<span class="gx-score">0.83</span>' in html


def test_a_card_names_the_language_of_its_text_to_screen_readers():
    assert '<p class="gx-text" lang="fr">' in views.card(ROW)
    assert '<p class="gx-text" lang="zh-Hans">' in views.card({**ROW, "language": "zho_Hans"})
    assert '<p class="gx-text" lang="und-Zzzz">' in views.card({**ROW, "language": "und_Zzzz"})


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
