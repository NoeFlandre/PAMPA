from concurrent.futures import ThreadPoolExecutor

import polars as pl
import pytest

from pampa_corpus.translate import invented
from pampa_corpus.translate.invented import Habits

NO_HABITS = Habits(frozenset(), pl.DataFrame(schema={"opening": pl.String, "share": pl.Float64}))
COMMISSION = "The Commission has not yet received any comments."
NAMES = ["Autohaus Bruckner", "Zimmerei Vogt", "Café Lind", "Hotel Post", "Gasthof Krug", "Metzgerei Uhl"]


def _rows(*pairs, language="deu_Latn"):
    return pl.DataFrame([(language, *pair) for pair in pairs], schema=invented.PAIR, orient="row")


def _marks(*pairs, known=NO_HABITS):
    return invented.invented(_rows(*pairs), known).to_list()


def test_a_number_is_lost_when_no_digit_of_the_source_is_in_the_english():
    assert invented.lost_numbers("Seite 45, 2008", "The page of the book") is True
    assert invented.lost_numbers("Seite 045, 2008", "Page 45") is False
    assert invented.lost_numbers("Seite 5", "The page") is None


def test_english_words_from_a_source_without_words_are_invented():
    assert _marks(
        ("https://a.de/x", "The site is closed"),
        ("https://a.de/x", "https://a.de/x"),
        ("https://a.de/x", "Closed"),
        ("Siehe https://a.de/x", "See the site"),
        ("52° 28′ N, 13° O", "The following table shows"),
        ("52° 28′ N, 13° O", "North, East"),
        ("52° 28′ N", "52° 28′ N"),
        ("北京", "The city of Beijing"),
        ("नदी 5", "The river number five"),
    ) == [True, False, False, False, True, False, False, False, False]


def test_a_sentence_that_nllb_repeats_is_invented():
    known = Habits(frozenset([COMMISSION]), NO_HABITS.openings)
    assert _marks(("Hotel Post", COMMISSION), ("Hotel Post", "Post Hotel"), known=known) == [True, False]


def test_an_opening_counts_by_how_often_the_numbers_after_it_are_lost():
    openings = pl.DataFrame({"opening": ["the first part of", "it is 0 km"], "share": [0.8, 0.4]})
    known = Habits(frozenset(), openings)
    assert _marks(
        ("Krug, S. 45", "The first part of the book"),
        ("Krug, S. 45", "The first part of page 45"),
        ("Krug Band", "The first part of the book"),
        ("Krug, S. 45", "It is 7 km away"),
        ("Krug, S. 45", "It is 45 km away"),
        ("Krug Band", "It is 7 km away"),
        ("Krug, S. 45", "Another opening here now"),
        known=known,
    ) == [True, False, True, True, False, False, False]


def test_texts_are_unrelated_when_few_of_their_letters_in_a_row_are_the_same():
    assert invented.unrelated(["deu"] * 3, NAMES[:3])
    assert not invented.unrelated(["deu"] * 3, ["Hotel Post A", "Hotel Post B", "Hotel Post C"])
    assert not invented.unrelated(["deu"] * 2, NAMES[:2])
    assert not invented.unrelated(["deu", "fra", "spa"], NAMES[:3])
    assert not invented.unrelated(["deu"] * 2 + ["fra"] * 2, NAMES[:4])


@pytest.fixture
def release(tmp_path, monkeypatch):
    # The command's test runs the real processes. Coverage sees only this one.
    monkeypatch.setattr(invented, "ProcessPoolExecutor", lambda workers, **_: ThreadPoolExecutor(workers))

    def _release(*frames):
        files = []
        for number, frame in enumerate(frames):
            files.append(tmp_path / "data" / "website" / "deu_Latn" / f"train-{number}.parquet")
            files[-1].parent.mkdir(parents=True, exist_ok=True)
            frame.with_columns(translation=pl.lit("nllb")).write_parquet(files[-1])
        return files

    return _release


def test_habits_are_found_in_all_the_files_of_a_release(release, tmp_path, steps):
    names = _rows(*((name, COMMISSION) for name in NAMES[:5]))
    alike = _rows(*((f"Hotel Post {letter}", "The post hotel is in the town.") for letter in "ABCDE"))
    few = _rows(*((name, "The house stands in the town.") for name in NAMES[:4]))
    short = _rows(*((name, "Good morning.") for name in NAMES))
    lost = _rows(
        *((f"Seite {n}", f"The first part is {'over' if n < 18 else f'over {n}'}") for n in range(10, 20))
    )
    kept = _rows(*((f"Seite {n}", f"The page is {n}") for n in range(10, 20)))
    rare = _rows(*((f"Band {n}", "The second part") for n in range(10, 19)))
    two_words = _rows(*((f"Heft {n}", "The book") for n in range(10, 20)))
    song = _rows(*((f"Lied {n}", "♪ song") for n in range(10, 20)))
    files = release(
        pl.concat([names[:3], alike, lost[:6], kept, rare]),
        pl.concat([names[2:], few, short, lost[5:], two_words, song]),
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    known = invented.habits(files, scratch, 2)
    assert known.sentences == {COMMISSION}
    assert known.openings.rows() == [("the first part is", 0.8), ("♪ song", 1.0)]
    assert list(scratch.iterdir()) == []
    assert {"files split by their English: started, 2 to do"} <= steps()


def test_only_the_translations_of_nllb_are_read(release, tmp_path):
    (file,) = release(_rows(*((name, COMMISSION) for name in NAMES)))
    english = pl.read_parquet(file).with_columns(
        translation=pl.when(pl.col("text") == NAMES[0]).then(pl.lit("nllb")).otherwise(pl.lit("original"))
    )
    english.write_parquet(file)
    (tmp_path / "scratch").mkdir()
    assert invented.habits([file], tmp_path / "scratch", 1).sentences == frozenset()
