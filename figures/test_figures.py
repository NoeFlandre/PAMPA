"""Tests of the diagrams' data and of the release check, without the Hub.

Run:  uv run --project ../packages/assessment --with ../packages/photos --with pytest pytest test_figures.py
"""

from __future__ import annotations

import json

import pytest

import read_data
import releases

RELEASE = {"repo": "someone/data", "tag": "v4.9", "revision": "abc"}


def test_the_numbers_are_those_of_the_releases() -> None:
    """numbers.json was read at the revisions of releases.csv. If not, run read_data.py again."""
    numbers = json.loads(read_data.NUMBERS.read_text(encoding="utf-8"))
    for dataset in ("corpus", "photos"):
        assert numbers[dataset]["revision"] == read_data.RELEASES[dataset]["revision"]


def test_the_teaser_is_that_of_the_releases() -> None:
    """teaser/data.json was read at the revisions of releases.csv. If not, run read_data.py again."""
    for dataset, revision in json.loads(read_data.TEASER.read_text(encoding="utf-8"))["revisions"].items():
        assert revision == read_data.RELEASES[dataset]["revision"]


def test_the_settings_are_those_of_the_code() -> None:
    """The settings on the diagrams are the ones the packages apply. If not, run read_data.py again."""
    numbers = json.loads(read_data.NUMBERS.read_text(encoding="utf-8"))
    assert numbers["settings"] == read_data.settings_numbers()


def test_an_excerpt_quotes_the_caption_word_for_word() -> None:
    """Parts of the caption are joined, and a part the caption does not hold is refused."""
    assert read_data.excerpt("Sand and low grass by a lake.", ("low grass", "lake")) == (
        '"… low grass … lake\u00a0…"'
    )
    with pytest.raises(ValueError, match="tall grass"):
        read_data.excerpt("Sand and low grass by a lake.", ("tall grass",))


def test_the_newest_release_is_fine() -> None:
    """Nothing to say when the figures read the newest tag, on its commit."""
    assert releases.problem(RELEASE, ["v4.8", "v4.9"], "abc") is None


def test_a_newer_release_is_named() -> None:
    """Versions compare as numbers: v4.10 is newer than v4.9."""
    assert "the newest release is v4.10" in str(releases.problem(RELEASE, ["v4.9", "v4.10"], "abc"))


def test_a_tag_that_moved_is_named() -> None:
    """The tag is the newest one, on another commit than the one the figures read."""
    assert "v4.9 is def, not abc" in str(releases.problem(RELEASE, ["v4.9"], "def"))
