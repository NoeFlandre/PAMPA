"""Shared helpers. No test touches the network or the real Hub (see fakes.py)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import offline
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from offline import little_land, offline_borders, steps
from pampa_common.retry import Pacer

from pampa_photos.fetch import links
from pampa_photos.publish import explorer

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["little_land", "offline_borders", "steps"]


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
    """Tests make no requests to the Hub: the explorer's own pacer may not slow them down."""
    monkeypatch.setattr(explorer, "_PACER", Pacer(1e9))


def pytest_configure() -> None:
    """The tests never reach the Hub, nor join the pull request that the environment names."""
    offline.pytest_configure()
    os.environ.pop("PHOTOS_PR", None)


@pytest.fixture(autouse=True)
def _offline_links(monkeypatch: pytest.MonkeyPatch) -> None:
    """`links.wikimedia_links` gives one Commons link instead of downloading the Google Landmarks v2 table."""
    commons = pl.DataFrame({"photo_id": ["5"], "url": ["https://upload.wikimedia.org/5.jpg"]})
    monkeypatch.setattr(links, "wikimedia_links", lambda: commons)
