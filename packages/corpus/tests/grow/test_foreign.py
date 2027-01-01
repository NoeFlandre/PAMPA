import polars as pl
import pytest

from pampa_corpus.grow.foreign import foreign, likely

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
        "Slot Gacor Hari Ini, link alternatif resmi",
        "ВАВАДА: онлайн казино и игровые автоматы",
        "Kasyno online z darmowe spiny",
        "สล็อต เว็บตรง และ บาคาร่า ออนไลน์",
        "Buy viagra, cialis and levitra, delivered to your door",
        "Payday loans with no credit check. Bad credit is welcome.",
        "Expired .com domain. A short, memorable, established domain ready to power your brand.",
        "Dit domein is te koop",
        "Index of /\nName Last modified Size\nProudly Served by LiteSpeed Web Server",
    ],
)
def test_a_notice_or_a_text_about_gambling_drugs_or_loans_is_squatted(text):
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
        "The casino has slots, poker and roulette. Free spins, free spins, FREE SPINS!",
        "The pharmacy sells viagra without prescription.",
        f"{LAKE * 40} The shop says: this domain is for sale. Account suspended. Checking your browser",
    ],
)
def test_the_owner_can_say_some_of_these_words(text):
    assert foreign(text) is None


@pytest.mark.parametrize(
    ("notice", "longest"),
    [("domain is for sale", 350), ("account suspended", 250), ("checking your browser", 150)],
)
def test_a_notice_is_short(notice, longest):
    before = longest - len(notice.split())
    assert foreign("mot " * before + notice)
    assert foreign("mot " * (before + 1) + notice) is None


@pytest.mark.parametrize(
    "text",
    [
        "TOGEL online, JUDI bola",  # a word that ends or starts where the text does
        "maxwin 2026 gacor",
        "data hk, rtp",
        "Viagra, cialis, porno",
        "ставка на спорт и 1win",
        "An account suspended",
        "Checking your browser",
        "This domain is for sale",
    ],
)
def test_a_text_that_is_not_the_owner_s_is_never_skipped(text):
    assert foreign(text)
    assert pl.select(likely(pl.lit(text))).item()


def test_an_ordinary_text_is_skipped():
    words = pl.DataFrame({"text": [LAKE, "A specialist of Cartpur", ""]})
    assert not words.select(likely(pl.col("text")))["text"].any()
