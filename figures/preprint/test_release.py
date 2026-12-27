"""Tests of the record of the drawn charts, and of the committed charts against it.

Run:  uv run --project ../../packages/corpus --with pytest pytest test_release.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import release


@pytest.fixture
def drawn(tmp_path: Path) -> Path:
    """A folder with one chart, drawn from the current Corpus release."""
    (tmp_path / "areas.pdf").write_bytes(b"a chart")
    release.record("corpus", ("areas.pdf",), tmp_path)
    return tmp_path


def test_every_committed_chart_is_drawn_from_the_current_release() -> None:
    """If not, run the script that draws it again (see the README)."""
    assert release.outdated(Path(__file__).parent) == []


def test_a_chart_just_drawn_is_up_to_date(drawn: Path) -> None:
    """Drawing another chart keeps the record of the first."""
    (drawn / "map.pdf").write_bytes(b"a map")
    release.record("photos", ("map.pdf",), drawn)
    assert release.outdated(drawn) == []


def test_a_new_release_makes_a_chart_outdated(drawn: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The release moved and the chart was not drawn again."""
    monkeypatch.setitem(release.RELEASES, "corpus", {"revision": "newer"})
    assert release.outdated(drawn) == ["areas.pdf: drawn from an older release of corpus"]


def test_a_chart_replaced_by_hand_is_refused(drawn: Path) -> None:
    """Its bytes are not those the script wrote. A chart with no record is refused too."""
    (drawn / "areas.pdf").write_bytes(b"another chart")
    (drawn / "new.pdf").write_bytes(b"unknown")
    assert release.outdated(drawn) == [
        "areas.pdf: not the file its script drew",
        "new.pdf: not the file its script drew",
    ]


def test_a_missing_chart_is_named(drawn: Path) -> None:
    """The record holds a chart that is gone."""
    (drawn / "areas.pdf").unlink()
    assert release.outdated(drawn) == [f"areas.pdf: in {release.RECORD} but not in the folder"]
    assert json.loads((drawn / release.RECORD).read_text(encoding="utf-8")).keys() == {"areas.pdf"}
