"""The commands that add texts, on the fake Hub: the stand-in for SaT cuts after a full stop and its space."""

from __future__ import annotations

import polars as pl
import pytest
import release
from rehearsal.in_process import gpu_libraries

from pampa_corpus.build.assemble import hashed
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import split
from pampa_corpus.translate import models

RELEASE = "v9.0"
PAGE, OLD_PAGE = release.page(0), release.page(1)
SENTENCES = pl.List(pl.String)


@pytest.fixture
def sat(hugging_face, monkeypatch):
    """The fake Hub with SaT, its tokenizer and GlotLID, and the stand-ins of the libraries that run them."""
    for repo, revision in (
        (split.SAT_REPO, split.SAT_REVISION),
        (split.TOKENIZER_REPO, split.TOKENIZER_REVISION),
    ):
        hugging_face.publish(repo, {"config.json": b"{}"}, "model", tags=(revision,))
    glotlid = {models.GLOTLID_FILE: b"GlotLID"}
    hugging_face.publish(models.GLOTLID_REPO, glotlid, "model", tags=(models.GLOTLID_REVISION,))
    with gpu_libraries(monkeypatch):
        yield hugging_face


def test_sat_cuts_at_the_end_of_a_line_only_when_asked(sat):
    splitter = split.Sat()
    assert splitter(["One. Two\nlines.", "Three."], lines=False) == [["One. ", "Two\nlines."], ["Three."]]
    assert splitter(["One. Two\nlines."], lines=True) == [["One. ", "Two", "lines."]]


def _row(source: str, document: str, at: int, text: str, place: int) -> dict[str, object]:
    row = release.sentence(source, "fra_Latn", text, place)
    return {**row, "id": hashed(pl.Series([f"{source}\x1f{document}\x1f{at}"]))[0]}


@pytest.fixture
def stored(sat):
    """A release whose rows of two places come from a page, an article, and a page that v4.0 split."""
    data = {
        "data/website/fra_Latn": [
            _row("website", PAGE, 0, "Un bois.", 0),
            _row("website", PAGE, 2, "Un lac.", 0),
            _row("website", OLD_PAGE, 7, "Autre règle.", 1),
        ],
        "data/wikipedia/fra_Latn": [
            _row("wikipedia", "article-0", 0, "Une forêt. ", 0),
            _row("wikipedia", "article-0", 1, "Un pré.", 0),
        ],
    }
    pages = pl.DataFrame(
        {
            "field": ["contact_website", "website", "website"],
            "url": [PAGE, PAGE, OLD_PAGE],
            "text": ["Un bois. 42\nUn lac.", "Un bois. 42\nUn lac.", "Autre règle."],
            "sentences": pl.Series([["Un bois."], ["Un bois."], None], dtype=SENTENCES),
        }
    )
    sections = pl.DataFrame(
        {
            "document_id": ["article-0", "article-0", "article-1"],
            "project": "wikipedia",
            "language": "fr",
            "revision_id": [100, 100, 101],
            "section_index": [1, 0, 0],
            "text": ["Un pré.", "Une forêt. ", "Sans ligne."],
        }
    )
    files = {
        **{release.shard(folder): release.parquet(release.rows(rows)) for folder, rows in data.items()},
        **release.fetched_texts(),
        release.shard("texts/website/pages"): release.parquet(pages),
        release.shard("texts/wikipedia/sections"): release.parquet(sections),
        release.shard("texts/wikivoyage/sections"): release.parquet(sections.clear()),
    }
    sat.publish(REPO, files, tags=(RELEASE,))
    return sat


@pytest.fixture
def check(stored, run, tmp_path):
    def _check(*options: object, revision: str = RELEASE, code: int = 0) -> str:
        work = ("--region", "testland", "--work", tmp_path / "check")
        return str(run("grow-check", "--revision", revision, *work, *options, code=code))

    return _check


def test_the_stored_texts_of_a_region_give_its_published_sentences(stored, check):
    before = stored.pull_requests(REPO)
    assert "PASS: sentences made again, of 4: 1.0000 (at least 0.999)" in check()
    assert "PASS: rows as published once added again, of 5: 1.0000 (at least 1.0)" in check("--at-least", 1)
    assert stored.pull_requests(REPO) == before


def test_a_sentence_that_its_text_does_not_give_fails_unless_enough_do(stored, check):
    path = release.shard("data/wikipedia/fra_Latn")
    files = {name: stored.read(REPO, name, RELEASE) for name in stored.files(REPO, RELEASE)}
    rows = release.rows(
        [_row("wikipedia", "article-0", at, text, 0) for at, text in enumerate(("Une ville.", "Un pré."))]
    )
    commit = stored.publish(REPO, {**files, path: release.parquet(rows)})
    printed = check(revision=commit, code=1)
    assert "FAIL: sentences made again, of 4: 0.7500 (at least 0.999)" in printed
    assert "'found': 'different', 'columns': ['text']" in printed
    assert "PASS" in check("--at-least", 0.75, revision=commit)
