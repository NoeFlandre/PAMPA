import polars as pl
import pytest

from pampa_corpus.build.assemble import hashed
from pampa_corpus.grow import split


class Identifier:
    """Finds the languages it is given."""

    def __init__(self, *found):
        self.found = found

    def predict(self, texts):
        assert len(texts) == len(self.found)
        return [label for label, _ in self.found], [probability for _, probability in self.found]


def on_bars(texts, *, lines):
    """Sentences end at a bar, and at the end of a line with ``lines``."""
    return [(text.replace("\n", "|") if lines else text).split("|") for text in texts]


def ids(source, document, *positions):
    return hashed(pl.Series([f"{source}\x1f{document}\x1f{at}" for at in positions])).to_list()


def pages(*texts):
    return pl.DataFrame({"url": [f"u{i}" for i in range(len(texts))], "text": texts})


def sections(*rows, language="fr", project="wikipedia"):
    return pl.DataFrame(
        [
            {
                "document_id": document,
                "project": project,
                "language": language,
                "revision_id": 7,
                "section_index": index,
                "text": text,
            }
            for document, index, text in rows
        ]
    )


def test_a_page_gives_its_sentences_and_one_without_letters_keeps_its_place():
    found = split.pages(
        pages(" A wood. | \n12\nA lake.", "Le bois."), on_bars, Identifier(("eng_Latn", 0.3), ("fra_Latn", 1))
    )
    assert found.columns == split.COLUMNS
    assert found["text"].to_list() == ["A wood.", "A lake.", "Le bois."]
    assert found["id"].to_list() == [*ids("website", "u0", 0, 2), *ids("website", "u1", 0)]
    assert found["url"].to_list() == ["u0", "u0", "u1"]
    assert found["language"].to_list() == ["eng_Latn", "eng_Latn", "fra_Latn"]
    assert set(found["source"]) == {"website"}


def test_two_letters_make_a_sentence_and_brackets_stay_in_a_page():
    found = split.pages(pages("a 1|ab|[ menu ] wood|[1]|[ab]"), on_bars, Identifier(("eng_Latn", 1)))
    assert found["text"].to_list() == ["ab", "[ menu ] wood", "[ab]"]


@pytest.mark.parametrize(
    ("label", "probability", "language"),
    [
        ("nno_Latn", 0.1, "nno_Latn"),  # SaT knows it: a page of its own languages keeps GlotLID's label
        ("tat_Cyrl", 0.9, "tat_Cyrl"),
        ("tat_Cyrl", 0.89, "und_Zzzz"),
        ("", 0.0, "und_Zzzz"),
    ],
)
def test_an_unsure_guess_of_a_language_that_sat_does_not_know_is_undetermined(label, probability, language):
    found = split.pages(pages("A wood."), on_bars, Identifier((label, probability)))
    assert found["language"].to_list() == [language]


def test_a_page_without_text_gives_nothing():
    assert split.pages(pages(""), on_bars, Identifier(("", 0.0))).is_empty()
    assert split.pages(pages().cast(pl.String), on_bars, Identifier()).is_empty()


def test_an_article_gives_its_sentences_in_the_order_of_its_sections():
    texts = sections(("d", 1, "Two \n lines. |Last."), ("d", 0, "First. "), ("e", 0, "Other."))
    found = split.articles(texts, on_bars)
    assert found["text"].to_list() == ["First. ", "Two \n lines. ", "Last.", "Other."]
    assert found["id"].to_list() == [*ids("wikipedia", "d", 0, 1, 2), *ids("wikipedia", "e", 0)]
    assert set(found["language"]) == {"fra_Latn"}
    assert set(found["url"]) == {"https://fr.wikipedia.org/w/index.php?oldid=7"}


def test_edit_links_and_lines_of_citations_leave_an_article():
    text = "[ edit ] |[1] [2]|[ modifier ] Le bois. |[ 3 ] 42|[note] Un lac."
    found = split.articles(sections(("d", 0, text), project="wikivoyage"), on_bars)
    assert found["text"].to_list() == ["Le bois. ", "[note] Un lac."]
    # The lines of brackets have no place in the document. The number that an edit link leaves has one.
    assert found["id"].to_list() == ids("wikivoyage", "d", 0, 2)


@pytest.mark.parametrize(
    ("edition", "language"),
    [
        ("simple", "eng_Latn"),
        ("nn", "nno_Latn"),
        ("zh-yue", "yue_Hani"),
        ("be-tarask", "bel_Cyrl"),
        ("ckb", "ckb_Arab"),
        ("sh", "hbs_Latn"),
        ("hr", "hrv_Latn"),
        ("bs", "bos_Latn"),
        ("arz", "arz_Arab"),
        ("azb", "azb_Arab"),
        ("pnb", "pnb_Arab"),
    ],
)
def test_an_edition_close_to_a_language_of_sat_is_split_under_its_own_language(edition, language):
    found = split.articles(sections(("d", 0, "One. |Two."), language=edition), on_bars)
    assert found["text"].to_list() == ["One. ", "Two."]
    assert set(found["language"]) == {language}
    assert set(found["url"]) == {f"https://{edition}.wikipedia.org/w/index.php?oldid=7"}


def test_an_edition_that_sat_does_not_know_is_left_out():
    assert split.articles(sections(("d", 0, "Text."), language="tt"), on_bars).is_empty()
