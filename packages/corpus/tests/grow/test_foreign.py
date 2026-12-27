import pytest

from pampa_corpus.grow.foreign import foreign

LAKE = "Un grand lac entouré de forêts, où vivent des castors et des loutres."


@pytest.mark.parametrize(
    "text",
    [
        "This domain is for sale\nContact the owner.",
        "lac.org\nThis domain may be for sale!",
        "Lac.org\nThis domain is available for purchase",
        "Diese Domain steht zum Verkauf",
        "This Account has been suspended.\nContact your hosting provider",
        "Best gamstop sites 2026\nOnline casino sites with free spins",
        "Meilleur casino en ligne. Tours gratuits. Bonus sans dépôt.",
    ],
)
def test_a_notice_of_sale_or_a_text_about_gambling_is_squatted(text):
    assert foreign(text) == "squatted"


@pytest.mark.parametrize(
    "text", ["Please wait while your request is being verified...", "Checking your browser"]
)
def test_a_wait_page_is_a_check_of_the_visitor(text):
    assert foreign(text) == "visitor_check"


@pytest.mark.parametrize(
    "text",
    [
        "",
        LAKE,
        "The hotel has a casino, a pool and a bar. Free spins on Monday, and a bookmaker next door.",
        f"{LAKE * 20} The village shop says: this domain is for sale. Checking your browser",
    ],
)
def test_the_owner_can_say_some_of_these_words(text):
    assert foreign(text) is None


def test_a_notice_has_at_most_150_words():
    notice = "domain is for sale"
    assert foreign("mot " * 146 + notice) == "squatted"
    assert foreign("mot " * 147 + notice) is None
