"""The known errors of the texts are counted, and a version where they jump is refused."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pytest

from pampa_corpus import known_errors
from pampa_corpus.tables import TEXT_ISSUES, TRANSLATION_FIELDS
from pampa_corpus.translate import route

CASINO = "Best online casino\nFree spins for all"
ROW = {
    "id": "0a",
    "source": "wikipedia",
    "url": "https://a.org",
    "text": "Un pré.",
    "text_en": "A field.",
    "translation": route.NLLB,
    "translation_language": "fra_Latn",
    "translation_flags": [],
    "text_issue": None,
}
TYPES = {"translation_flags": pl.List(pl.String), "text_issue": pl.String, "text_en": pl.String}


def _data(root: Path, *rows: Mapping[str, object], name: str = "0") -> Path:
    """A release whose ``data/`` has ``rows``: what each changes in ``ROW``."""
    file = root / f"data/any/eng_Latn/train-{name}.parquet"
    file.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([{**ROW, **row} for row in rows], schema_overrides=TYPES).write_parquet(file)
    return root


@pytest.fixture(autouse=True)
def _threads(monkeypatch):
    monkeypatch.setattr(known_errors, "ProcessPoolExecutor", lambda workers, **_: ThreadPoolExecutor(workers))


def _accept_invented(monkeypatch: pytest.MonkeyPatch) -> None:
    """One Wikipedia sentence in ten is accepted as invented, and no other error."""
    monkeypatch.setattr(known_errors, "SIZES", {"wikipedia": 1000, "website": 1000, "web pages": 1000})
    monkeypatch.setattr(known_errors, "ACCEPTED", {"wikipedia": {"invented": 100}})


def _sentences(wrong: int, of: int, **error: object) -> list[dict[str, object]]:
    return [{"id": f"{n:04}", **(error if n < wrong else {})} for n in range(of)]


@pytest.mark.parametrize(
    ("wrong", "of", "jumps"), [(130, 1000, False), (131, 1000, True), (75, 500, False), (76, 500, True)]
)
def test_an_error_jumps_above_its_accepted_share_by_a_tenth_and_twenty(
    tmp_path, monkeypatch, wrong, of, jumps
):
    _accept_invented(monkeypatch)
    root = _data(tmp_path, *_sentences(wrong, of, translation_flags=["invented"]))
    found = known_errors.jumps(root)
    assert found.height == jumps
    if jumps:
        assert found.row(0, named=True) == {
            "where": "wikipedia", "error": "invented", "found": wrong, "of": of,
            "allowed": wrong - 1, "example": "0000",
        }  # fmt: skip


def test_an_error_that_was_never_accepted_jumps_after_twenty(tmp_path, monkeypatch):
    _accept_invented(monkeypatch)
    gambling = {"source": "website", "text_issue": "gambling"}
    assert known_errors.jumps(_data(tmp_path, *_sentences(20, 30, **gambling))).is_empty()
    [row] = known_errors.jumps(_data(tmp_path, *_sentences(21, 30, **gambling))).rows(named=True)
    assert (row["where"], row["error"], row["found"]) == ("website", "gambling", 21)


def test_a_sentence_with_two_flags_has_two_errors(tmp_path):
    rows = known_errors.counts(_data(tmp_path, {"translation_flags": ["invented", "truncated"]}))
    assert sorted(rows["error"]) == ["invented", "truncated"]


def test_the_pages_of_someone_else_are_found_when_nothing_marks_them(tmp_path):
    lines = [
        {"id": f"{n}{i}", "source": source, "url": url, "text": line, "text_issue": issue}
        for n, (source, url, text, issue) in enumerate(
            [
                ("website", "https://casino.org", CASINO, None),
                ("website", "https://wait.org", "Checking your browser", None),
                ("website", "https://known.org", CASINO, "gambling"),
                ("website", "https://lake.org", "A lake.\nA casino.", None),
                ("wikipedia", "https://wiki.org", CASINO, None),
            ]
        )
        for i, line in enumerate(text.splitlines())
    ]
    _data(tmp_path, *lines)
    _data(tmp_path, *lines[:2], name="1")  # a page whose sentences are in two files is one page
    pages = known_errors.counts(tmp_path).filter(pl.col("where") == "web pages").sort("error")
    assert pages.drop("where").rows() == [
        ("squatted, not marked", 1, 4, "https://casino.org"),
        ("visitor_check, not marked", 1, 4, "https://wait.org"),
    ]


WRONG = {"text": "12 ha", "text_en": "12 acres"}
FOOTER = "modifier - modifier le code - modifier Wikidata"


@pytest.mark.parametrize(
    ("row", "rules_say"),
    [
        (WRONG, ["unit_changed"]),
        (WRONG | {"translation_flags": ["unit_changed", "number_changed"]}, ["unit_changed"]),
        ({"translation_flags": ["number_changed"]}, []),  # marked by older rules
        ({"text": FOOTER, "id": "1a"}, ["edit_footer"]),
    ],
)
def test_a_sentence_without_the_marks_that_the_rules_give_is_named(tmp_path, row, rules_say):
    found = known_errors.unmarked(_data(tmp_path, row))
    assert found.select("id", "rules_say").rows() == [(row.get("id", "0a"), rules_say)]


@pytest.mark.parametrize(
    "row",
    [
        {},
        WRONG | {"translation_flags": ["truncated", "unit_changed"]},
        WRONG | {"translation_flags": ["invented"]},  # an invented one has no other flag of these
        WRONG | {"translation": "original"},
        WRONG | {"id": "1a"},  # not one of the sentences that are looked at
        {"text": FOOTER, "text_issue": "edit_footer"},
        {"text": FOOTER, "source": "website"},
    ],
)
def test_a_sentence_with_its_marks_is_right(tmp_path, row):
    assert known_errors.unmarked(_data(tmp_path, row)).is_empty()


def test_what_is_accepted_names_errors_that_exist():
    (flags,) = (c.values for f in TRANSLATION_FIELDS for c in f.columns if c.name == "translation_flags")
    assert set(known_errors.ACCEPTED) <= set(known_errors.SIZES)
    for where, errors in known_errors.ACCEPTED.items():
        names = {error.removesuffix(known_errors.NOT_MARKED) for error in errors}
        allowed = {"squatted", "visitor_check"} if where == known_errors.PAGES else {*flags, *TEXT_ISSUES}
        assert names <= allowed
