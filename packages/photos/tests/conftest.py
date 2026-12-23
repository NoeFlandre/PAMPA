"""Shared helpers. No test touches the network or the real Hub (see fakes.py)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from huggingface_hub import constants
from pampa_common import countries, worldmap

from pampa_photos import explorer, hub, links

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def write_table():
    """Write a dict of columns (or a pyarrow table) to a Parquet file and return its path."""

    def _write(path: Path, data: dict[str, Any] | pa.Table) -> Path:
        table = data if isinstance(data, pa.Table) else pa.table(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        return path

    return _write


@pytest.fixture
def hub_root(tmp_path: Path) -> Path:
    """An empty folder that plays the dataset repo for FakeHub."""
    root = tmp_path / "hub"
    root.mkdir()
    return root


@pytest.fixture(autouse=True)
def _no_pacing(monkeypatch):
    """Tests make no requests to the Hub: no pacer may slow them down (the explorer has its own)."""

    monkeypatch.setattr(hub, "PACER", hub.Pacer(1e9))
    monkeypatch.setattr(explorer, "_PACER", hub.Pacer(1e9))


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """A test that reaches for the real Hub fails at once, instead of passing only when the network is up."""

    def refuse() -> None:
        raise AssertionError("tests make no network requests: fake the Hub (see fakes.py)")

    monkeypatch.setattr(hub, "get_session", refuse)


def pytest_configure() -> None:
    """The tests never reach the Hub: no token, and huggingface_hub offline.

    A test whose fake misses a call then fails instead of writing to the real repos with the runner's token.
    """
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PHOTOS_PR"):
        os.environ.pop(name, None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CODE_COMMIT"] = "0123abc"  # the commit a job exports (dispatch.sh), named in the footers
    constants.HF_HUB_OFFLINE = True
    constants.HF_TOKEN_PATH = os.devnull


# One square country, Testland, on [0, 10] x [0, 10]: tests place their photos without downloading borders.
TESTLAND = countries.borders_from(
    [
        {
            "properties": {"ADMIN": "Testland", "CONTINENT": "Europe"},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
        }
    ]
)


@pytest.fixture(autouse=True)
def _offline_borders(monkeypatch: pytest.MonkeyPatch) -> None:
    """`countries.natural_earth` gives TESTLAND instead of downloading the pinned borders."""
    monkeypatch.setattr(countries, "natural_earth", lambda: TESTLAND)


@pytest.fixture(autouse=True)
def _offline_links(monkeypatch: pytest.MonkeyPatch) -> None:
    """`links.wikimedia_links` gives one Commons link instead of downloading the Google Landmarks v2 table."""
    commons = pl.DataFrame({"photo_id": ["5"], "url": ["https://upload.wikimedia.org/5.jpg"]})
    monkeypatch.setattr(links, "wikimedia_links", lambda: commons)


@pytest.fixture(autouse=True)
def _little_land(monkeypatch: pytest.MonkeyPatch) -> None:
    """Maps draw no land: the world's land cells take seconds a map to draw."""
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: [])
